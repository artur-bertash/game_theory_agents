# One self-deleting server shared by the CPU runner (Haiku) and the GPU sessions:
# reads the S3 bucket, writes only results/, no inbound ports (shell via Session Manager),
# outbound HTTPS only, and shutting down deletes it.
terraform {
  required_providers {
    aws = { source = "hashicorp/aws" }
  }
}

variable "name" { type = string }
variable "bucket" { type = string }
variable "instance_type" { type = string }
variable "ami" { type = string }
variable "zone" {
  description = "availability zone; null lets AWS pick"
  type        = string
  default     = null
}
variable "volume_gb" { type = number }
variable "user_data" { type = string }
variable "description" { type = string }
variable "extra_statements" {
  description = "IAM statements on top of S3 access (e.g. Bedrock for the runner)"
  type        = list(any)
  default     = []
}

resource "aws_iam_role" "this" {
  name = var.name
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "ec2.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy" "this" {
  role = aws_iam_role.this.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = concat(var.extra_statements, [
      {
        Effect   = "Allow"
        Action   = "s3:ListBucket"
        Resource = "arn:aws:s3:::${var.bucket}"
      },
      {
        Effect   = "Allow"
        Action   = "s3:GetObject"
        Resource = "arn:aws:s3:::${var.bucket}/*"
      },
      {
        Effect   = "Allow"
        Action   = "s3:PutObject"
        Resource = "arn:aws:s3:::${var.bucket}/results/*"
      },
    ])
  })
}

resource "aws_iam_role_policy_attachment" "ssm" {
  role       = aws_iam_role.this.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_instance_profile" "this" {
  name = var.name
  role = aws_iam_role.this.name
}

resource "aws_security_group" "this" {
  name        = var.name
  description = var.description
  egress {
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "this" {
  ami                                  = var.ami
  instance_type                        = var.instance_type
  availability_zone                    = var.zone
  iam_instance_profile                 = aws_iam_instance_profile.this.name
  vpc_security_group_ids               = [aws_security_group.this.id]
  associate_public_ip_address          = true
  instance_initiated_shutdown_behavior = "terminate" # shutting down deletes the server, ending billing
  user_data                            = var.user_data
  user_data_replace_on_change          = true # boot scripts only run on first boot

  metadata_options {
    http_tokens = "required"
  }
  root_block_device {
    volume_size = var.volume_gb
    volume_type = "gp3"
    encrypted   = true
  }
  tags = { Name = var.name }

  timeouts {
    create = "3m" # a sold-out zone is retried silently until this expires
  }
  lifecycle {
    ignore_changes = [ami] # a new AMI release must not replace a running server
  }
  depends_on = [aws_iam_role_policy.this]
}

output "instance_id" {
  value = aws_instance.this.id
}
