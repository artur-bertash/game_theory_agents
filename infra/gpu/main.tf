# One NVIDIA L4 server that runs one GPU session (smoke, ladder or quant), copies
# results to S3, then deletes itself. A new session = a new apply.
terraform {
  required_providers {
    aws = { source = "hashicorp/aws" }
  }
}

provider "aws" {
  region = "us-east-2"
  default_tags {
    tags = { project = "game_theory_agents" }
  }
}

variable "session" {
  description = "smoke (tiny model check), ladder (speed steps + Nsight) or quant (16/8/4-bit tournaments + leans)"
  type        = string
  validation {
    condition     = contains(["smoke", "ladder", "quant"], var.session)
    error_message = "session must be smoke, ladder or quant"
  }
}

variable "repeats" {
  description = "quant session: full tournaments per model size"
  type        = number
  default     = 3
}

variable "max_hours" {
  description = "hard stop: the server deletes itself after this long, whatever it is doing"
  type        = number
  default     = 6
}

data "aws_caller_identity" "me" {}

data "aws_ssm_parameter" "ami" { # AWS image with NVIDIA drivers installed
  name = "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-amazon-linux-2023/latest/ami-id"
}

locals {
  bucket = "game-theory-agents-${data.aws_caller_identity.me.account_id}" # created by infra/storage
}

module "server" { # S3 access only: the model runs on the server, no Bedrock
  source        = "../server"
  name          = "game-theory-gpu"
  description   = "No inbound; outbound HTTPS only (S3, Hugging Face, PyPI)"
  bucket        = local.bucket
  instance_type = "g6.2xlarge" # 1x L4 (24 GB), 8 vCPU, 32 GB RAM, ~$0.98/h
  ami           = data.aws_ssm_parameter.ami.insecure_value
  volume_gb     = 150 # three 8B model versions (~31 GB) + vLLM + Nsight reports
  user_data = templatefile("${path.module}/boot.sh", {
    bucket = local.bucket, session = var.session, repeats = var.repeats, max_minutes = var.max_hours * 60
  })
}

output "instance_id" {
  value = module.server.instance_id
}
