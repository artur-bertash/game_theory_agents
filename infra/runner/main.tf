# One small CPU server that runs the LLM tournament entry unattended, then terminates itself.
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

resource "aws_iam_role" "runner" {
  name = "game-theory-runner"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "ec2.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy" "runner" {
  role = aws_iam_role.runner.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "InvokeHaikuOnly"
        Effect = "Allow"
        Action = "bedrock:InvokeModel"
        Resource = [
          "arn:aws:bedrock:us-east-2:${local.account}:inference-profile/us.${local.haiku}",
          "arn:aws:bedrock:us-east-2:${local.account}:inference-profile/global.${local.haiku}",
          "arn:aws:bedrock:*::foundation-model/${local.haiku}",
        ]
      },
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

# Shell access through Session Manager: no SSH key, no open ports.
resource "aws_iam_role_policy_attachment" "ssm" {
  role       = aws_iam_role.runner.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_instance_profile" "runner" {
  name = "game-theory-runner"
  role = aws_iam_role.runner.name
}

resource "aws_security_group" "runner" {
  name        = "game-theory-runner"
  description = "No inbound; outbound HTTPS only"
  egress {
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "runner" {
  ami                                  = data.aws_ssm_parameter.ami.insecure_value
  instance_type                        = "c7i-flex.large"
  iam_instance_profile                 = aws_iam_instance_profile.runner.name
  vpc_security_group_ids               = [aws_security_group.runner.id]
  associate_public_ip_address          = true
  instance_initiated_shutdown_behavior = "terminate" # shutting down deletes the server, ending billing
  user_data                            = templatefile("${path.module}/boot.sh", { bucket = local.bucket, entry_args = var.entry_args })
  user_data_replace_on_change          = true # boot.sh only runs on first boot, so new settings need a new server

  metadata_options {
    http_tokens = "required"
  }
  root_block_device {
    volume_size = 12
    volume_type = "gp3"
    encrypted   = true
  }
  tags = { Name = "game-theory-runner" }

  lifecycle {
    ignore_changes = [ami] # a new AMI release must not replace a running server
  }
  depends_on = [aws_iam_role_policy.runner]
}

output "instance_id" {
  value = aws_instance.runner.id
}
