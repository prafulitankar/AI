#This is the working version of Python which validate the CF template (cfn-lint and checkov) if template not in proper format then it 
#send the CF template to AI model for repair with the MAX tries is 3 if not repaired by AI model it then it sends the SNS notification for failure
#if template is valid then CF template stored in validation folder and SNS notification sent for success and it also accept the stack_name
#environment and region field
#from CF generation Lambda it works with the CF Generation Lambda with the Version:https://github.com/prafulitankar/AI/blob/main/Phase1/cf_generation_v5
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

#Lambda Client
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

    try:
        response = sns.publish(
            TopicArn=topic_arn,
            Subject="CloudFormation Template Validation Failed",
            Message=message
        )

        print(
            f"SNS notification sent successfully. "
            f"MessageId={response['MessageId']}"
        )

    except Exception as e:
        print(
            f"Failed to publish SNS notification: {e}"
        )

def send_success_notification(
    bucket,
    source_key,
    validation_key,
    repaired,
    region
):
    """
    Send SNS notification when validation succeeds.
    """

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

The template has been successfully validated and stored in validation/.
"""

    try:
        response = sns.publish(
            TopicArn=topic_arn,
            Subject="CloudFormation Template Validation Successful",
            Message=message
        )

        print(
            f"Success SNS notification sent. "
            f"MessageId={response['MessageId']}"
        )

    except Exception as e:
        print(
            f"Failed to send success SNS notification: "
            f"{str(e)}"
        )

def run_command(tool_name, command):
    print(f"Running {' '.join(command)}")

    start_time = time.time()

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=300
        )
    except subprocess.TimeoutExpired:
        raise ValidationError(
            f"{tool_name} timed out after 300 seconds"
        )

    duration = round(
        time.time() - start_time,
        2
    )

    print(
        f"{tool_name} finished in "
        f"{duration} seconds"
    )

    if result.returncode != 0:

        error_message = (
            f"\n=== {tool_name} FAILED ===\n"
            f"Return Code: {result.returncode}\n\n"
            f"STDOUT:\n{result.stdout}\n\n"
            f"STDERR:\n{result.stderr}"
        )

        raise ValidationError(error_message)

    print(f"{tool_name} validation passed")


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

        print(f"Received event: {event}")

        required_fields = [
        "bucket",
        "key",
        "stack_name",
        "environment",
        "region"
        ]

        missing_fields = [
        field
        for field in required_fields
        if not event.get(field)
        ]

        bucket = event["bucket"]
        key = event["key"]
        stack_name = event["stack_name"]
        environment = event["environment"].lower()
        region = event.get("region", "ap-south-1")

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

        print("Download successful")

        with open(
            local_file,
            "r",
            encoding="utf-8"
        ) as file:
            yaml_content = file.read()

        max_retries = 3
        repaired = False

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
                ) as file:
                    file.write(yaml_content)

                validate_template(local_file)

                print(
                    "Validation successful"
                )

                break

            except ValidationError as ve:

                print(
                    f"Validation failed on attempt "
                    f"{attempt + 1}"
                )

                print(str(ve))

                if attempt == max_retries - 1:
                    raise

                repaired = True

                yaml_content = repair_template(
                    yaml_content,
                    str(ve)
                )

                print(
                    "Template repaired. "
                    "Retrying validation..."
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

        print(
            f"Validated template stored at "
            f"{validation_key}"
        )

        send_success_notification(
        bucket=bucket,
        source_key=key,
        validation_key=validation_key,
        repaired=repaired,
        region=region
)
        lambda_client.invoke(
           FunctionName=os.environ["DEPLOYMENT_LAMBDA_NAME"],
           InvocationType="Event",  # Async
           Payload=json.dumps({
                "bucket": bucket,
                "validation_key": validation_key,
                "stack_name": stack_name,
                "environment": environment,
                "region": region
    })
)

        print(
            f"Deployment Lambda invoked for "
            f"{stack_name}"
)

        return {
            "statusCode": 200,
            "message": "Validation Successful",
            "source_key": key,
            "validation_key": validation_key,
            "repaired": repaired,
            "stack_name": stack_name,
            "environment": environment,
            "region": region
        }

    except ValidationError as e:

        print(
            f"Validation failed after all retries: "
            f"{e}"
        )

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

        print(f"Unexpected error: {e}")

        send_notification(
            bucket if "bucket" in locals() else "Unknown",
            key if "key" in locals() else "Unknown",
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
                f"Deleted temporary file "
                f"{local_file}"
            )

