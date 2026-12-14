# Results bucket. Separate state, so destroying the runner never touches results.
terraform {
  required_providers {
    aws = { source = "hashicorp/aws" }
  }
}

provider "aws" {
  region = "us-east-2"
}

data "aws_caller_identity" "me" {}

resource "aws_s3_bucket" "results" {
  bucket = "game-theory-agents-${data.aws_caller_identity.me.account_id}"
}

resource "aws_s3_bucket_public_access_block" "results" {
  bucket                  = aws_s3_bucket.results.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

output "bucket" {
  value = aws_s3_bucket.results.bucket
}
