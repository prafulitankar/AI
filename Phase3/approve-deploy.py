#This Lambda able to deploy the stack in Dev env only but not wait until stack completed and not able to check the stack status 
#like update_complete , Rollback_completed, Failed etc, It took the input from validation Lambda in form of "bucket": "prft-gen-ai-praful",
#"validation_key": "validation/2026/09/28/dev8-vpc.yaml","stack_name": "dev-8-vpc-stack","environment": "dev","region": "ap-south-1"
#It works with the Validation Lambda Version : https://github.com/prafulitankar/AI/blob/main/Layer/Validation-And-S3-Upload-Layer/src/handler.py
#Note if no region provided it will take us-east-1 by default
import json
import os
import re
import time
import boto3
import subprocess
import posixpath

from portkey_ai import Portkey

# AWS Clients
s3 = boto3.client("s3")
sns = boto3.client("sns")
lambda_client = boto3.client("lambda")

# Portkey Client
portkey = Portkey(
    base_url="https://portkeygateway.perficient.com/v1",
    api_key=os.environ["PORTKEY_API_KEY"]
)


class ValidationError(Exception):
    pass


def send_notification(bucket, key, error_message):

    topic_arn = os.environ.get("SNS_TOPIC_ARN")

    if not topic_arn:
        print("SNS_TOPIC_ARN not configured")
        return

    error_message = str(error_message)[:5000]

    message = f"""
CloudFormation Template Validation Failed

Bucket:
{bucket}

Object Key:
{key}

Validation Error:
{error_message}

The template could not be repaired automatically.
"""

    sns.publish(
        TopicArn=topic_arn,
        Subject="CloudFormation Template Validation Failed",
        Message=message
    )


def send_success_notification(
    bucket,
    source_key,
    validation_key,
    repaired,
    region
):

    topic_arn = os.environ.get("SNS_TOPIC_ARN")

    if not topic_arn:
        print("SNS_TOPIC_ARN not configured")
        return

    repair_status = "Yes" if repaired else "No"

    message = f"""
CloudFormation Template Validation Successful

Bucket:
{bucket}

Source Key:
{source_key}

Validation Key:
{validation_key}

Template Repaired:
{repair_status}

Region:
{region}

The template has been successfully validated.
"""

    sns.publish(
        TopicArn=topic_arn,
        Subject="CloudFormation Template Validation Successful",
        Message=message
    )


def run_command(tool_name, command):

    print(f"Running {' '.join(command)}")

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=300,
            check=False
        )

    except subprocess.TimeoutExpired:

        raise ValidationError(
            f"{tool_name} timed out after 300 seconds"
        )

    if result.returncode != 0:

        raise ValidationError(
            f"""
=== {tool_name} FAILED ===

STDOUT:
{result.stdout}

STDERR:
{result.stderr}
"""
        )


def validate_template(template_file):

    run_command(
        "cfn-lint",
        [
            "cfn-lint",
            template_file
        ]
    )

    run_command(
        "checkov",
        [
            "checkov",
            "-f",
            template_file,
            "--framework",
            "cloudformation",
            "--quiet",
            "--skip-download"
        ]
    )


def repair_template(
    template_content,
    validation_error
):

    prompt = f"""
You are an AWS CloudFormation expert.

The following template failed validation.

Validation Error:
{validation_error}

Requirements:

1. Fix all cfn-lint issues.
2. Fix all Ref references.
3. Fix all Fn::GetAtt references.
4. Fix all DependsOn references.
5. Add missing resources if required.
6. Preserve original functionality.
7. Return only CloudFormation YAML.
8. Do not return markdown code fences.

Template:

{template_content}
"""

    response = portkey.chat.completions.create(
        model="@aws-bedrock-use2/us.anthropic.claude-opus-4-6-v1",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an AWS CloudFormation "
                    "repair specialist."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0,
        max_tokens=4096
    )

    repaired_yaml = (
        response.choices[0]
        .message.content
    )

    repaired_yaml = re.sub(
        r"^```yaml\s*",
        "",
        repaired_yaml
    )

    repaired_yaml = re.sub(
        r"^```\s*",
        "",
        repaired_yaml
    )

    repaired_yaml = re.sub(
        r"\s*```$",
        "",
        repaired_yaml
    )

    return repaired_yaml.strip()


def lambda_handler(event, context):

    local_file = None
    bucket = "Unknown"
    key = "Unknown"

    try:

        print("Received Event:")
        print(json.dumps(event))

        required_fields = [
            "bucket",
            "key",
            "stack_name",
            "environment",
            "region",
            "operation"
        ]

        missing_fields = [
            field
            for field in required_fields
            if not event.get(field)
        ]

        if missing_fields:
            raise Exception(
                f"Missing required fields: {', '.join(missing_fields)}"
            )

        bucket = event["bucket"]
        key = event["key"]
        stack_name = event["stack_name"]

        environment = (
            event["environment"]
            .lower()
            .strip()
        )

        region = event.get(
            "region",
            "ap-south-1"
        )

        operation = event.get(
            "operation",
            "create"
        ).lower()

        VALID_REGIONS = [
            "ap-south-1",
            "us-east-1",
            "us-west-2",
            "eu-west-1"
        ]

        if region not in VALID_REGIONS:
            raise Exception(
                f"Invalid region: {region}"
            )

        VALID_OPERATIONS = [
            "create",
            "update",
            "delete"
        ]

        if operation not in VALID_OPERATIONS:
            raise Exception(
                f"Invalid operation: {operation}"
            )

        filename = posixpath.basename(key)

        local_file = f"/tmp/{filename}"

        print(
            f"Downloading s3://{bucket}/{key}"
        )

        s3.download_file(
            bucket,
            key,
            local_file
        )

        with open(
            local_file,
            "r",
            encoding="utf-8"
        ) as f:
            yaml_content = f.read()

        repaired = False
        max_retries = 3

        for attempt in range(max_retries):

            try:

                print(
                    f"Validation Attempt "
                    f"{attempt + 1}/{max_retries}"
                )

                with open(
                    local_file,
                    "w",
                    encoding="utf-8"
                ) as f:
                    f.write(yaml_content)

                validate_template(local_file)

                print("Validation successful")

                break

            except ValidationError as ve:

                print(str(ve))

                if attempt == max_retries - 1:
                    raise

                repaired = True

                yaml_content = repair_template(
                    yaml_content,
                    str(ve)
                )

        validation_key = key.replace(
            "raw/",
            "validation/"
        )

        s3.put_object(
            Bucket=bucket,
            Key=validation_key,
            Body=yaml_content.encode("utf-8")
        )

        send_success_notification(
            bucket=bucket,
            source_key=key,
            validation_key=validation_key,
            repaired=repaired,
            region=region
        )

        lambda_client.invoke(
            FunctionName=os.environ[
                "DEPLOYMENT_LAMBDA_NAME"
            ],
            InvocationType="Event",
            Payload=json.dumps({
                "bucket": bucket,
                "validation_key": validation_key,
                "stack_name": stack_name,
                "environment": environment,
                "region": region,
                "operation": operation
            })
        )

        print(
            f"Deployment Lambda invoked for {stack_name}"
        )

        return {
            "statusCode": 200,
            "message": "Validation Successful",
            "source_key": key,
            "validation_key": validation_key,
            "repaired": repaired,
            "stack_name": stack_name,
            "environment": environment,
            "region": region,
            "operation": operation
        }

    except ValidationError as e:

        send_notification(
            bucket,
            key,
            str(e)
        )

        return {
            "statusCode": 400,
            "message": "Validation Failed",
            "error": str(e)
        }

    except Exception as e:

        send_notification(
            bucket,
            key,
            str(e)
        )

        return {
            "statusCode": 500,
            "message": "Unexpected Error",
            "error": str(e)
        }

    finally:

        if (
            local_file
            and os.path.exists(local_file)
        ):
            os.remove(local_file)

            print(
                f"Deleted temp file: {local_file}"
            )
