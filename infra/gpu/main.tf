# One NVIDIA L4 server that runs one GPU session (smoke, ladder or quant), copies
# results to S3, then terminates itself. A new session = a new apply.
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
  description = "smoke (tiny model check, ~15 min), ladder (speed steps + Nsight) or quant (16/8/4-bit tournaments + leans)"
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

resource "aws_iam_role" "gpu" {
  name = "game-theory-gpu"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "ec2.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy" "gpu" { # S3 only: the model runs on the server, no Bedrock
  role = aws_iam_role.gpu.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = "s3:ListBucket"
        Resource = "arn:aws:s3:::${local.bucket}"
      },
      {
        Effect   = "Allow"
        Action   = "s3:GetObject"
        Resource = "arn:aws:s3:::${local.bucket}/*"
      },
      {
        Effect   = "Allow"
        Action   = "s3:PutObject"
        Resource = "arn:aws:s3:::${local.bucket}/results/*"
      },
    ]
  })
}

resource "aws_iam_role_policy_attachment" "ssm" { # shell access through Session Manager, no open ports
  role       = aws_iam_role.gpu.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_instance_profile" "gpu" {
  name = "game-theory-gpu"
  role = aws_iam_role.gpu.name
}

resource "aws_security_group" "gpu" {
  name        = "game-theory-gpu"
  description = "No inbound; outbound HTTPS only (S3, Hugging Face, PyPI)"
  egress {
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "gpu" {
  ami                                  = data.aws_ssm_parameter.ami.insecure_value
  instance_type                        = "g6.2xlarge" # 1x L4 (24 GB), 8 vCPU, 32 GB RAM, ~$0.98/h
  iam_instance_profile                 = aws_iam_instance_profile.gpu.name
  vpc_security_group_ids               = [aws_security_group.gpu.id]
  associate_public_ip_address          = true
  instance_initiated_shutdown_behavior = "terminate" # shutting down deletes the server, ending billing
  user_data = templatefile("${path.module}/boot.sh", {
    bucket = local.bucket, session = var.session, repeats = var.repeats, max_minutes = var.max_hours * 60
  })
  user_data_replace_on_change = true

  metadata_options {
    http_tokens = "required"
  }
  root_block_device {
    volume_size = 150 # three 8B model versions (~31 GB) + vLLM + Nsight reports
    volume_type = "gp3"
    encrypted   = true
  }
  tags = { Name = "game-theory-gpu-${var.session}" }

  lifecycle {
    ignore_changes = [ami]
  }
  depends_on = [aws_iam_role_policy.gpu]
}

output "instance_id" {
  value = aws_instance.gpu.id
}
