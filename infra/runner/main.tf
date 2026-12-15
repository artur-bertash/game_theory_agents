# One small CPU server that runs the LLM tournament entry on Bedrock unattended, then deletes itself.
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

variable "entry_args" {
  description = "arguments for scripts/llm_entry.py; the default is the full entry"
  type        = string
  default     = "--run-dir results/entry/haiku-neutral"
  # short trial: -var 'entry_args=--run-dir results/entry/trial --opponents k92r self --lengths 63'
}

data "aws_caller_identity" "me" {}

data "aws_ssm_parameter" "ami" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
}

locals {
  account = data.aws_caller_identity.me.account_id
  bucket  = "game-theory-agents-${local.account}" # created by infra/storage
  haiku   = "anthropic.claude-haiku-4-5-20251001-v1:0"
}

module "server" {
  source        = "../server"
  name          = "game-theory-runner"
  description   = "No inbound; outbound HTTPS only"
  bucket        = local.bucket
  instance_type = "c7i-flex.large"
  ami           = data.aws_ssm_parameter.ami.insecure_value
  volume_gb     = 12
  user_data     = templatefile("${path.module}/boot.sh", { bucket = local.bucket, entry_args = var.entry_args })
  extra_statements = [{
    Sid    = "InvokeHaikuOnly"
    Effect = "Allow"
    Action = "bedrock:InvokeModel"
    Resource = [
      "arn:aws:bedrock:us-east-2:${local.account}:inference-profile/us.${local.haiku}",
      "arn:aws:bedrock:us-east-2:${local.account}:inference-profile/global.${local.haiku}",
      "arn:aws:bedrock:*::foundation-model/${local.haiku}",
    ]
  }]
}

# resources moved into the shared module; these keep the running server as it is
moved {
  from = aws_iam_role.runner
  to   = module.server.aws_iam_role.this
}
moved {
  from = aws_iam_role_policy.runner
  to   = module.server.aws_iam_role_policy.this
}
moved {
  from = aws_iam_role_policy_attachment.ssm
  to   = module.server.aws_iam_role_policy_attachment.ssm
}
moved {
  from = aws_iam_instance_profile.runner
  to   = module.server.aws_iam_instance_profile.this
}
moved {
  from = aws_security_group.runner
  to   = module.server.aws_security_group.this
}
moved {
  from = aws_instance.runner
  to   = module.server.aws_instance.this
}

output "instance_id" {
  value = module.server.instance_id
}
