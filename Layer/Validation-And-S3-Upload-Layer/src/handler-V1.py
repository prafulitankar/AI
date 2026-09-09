#with this code checkov has been stuck and not validated the template
import os
import boto3
import subprocess
import posixpath

# AWS Clients
s3 = boto3.client("s3")
sns = boto3.client("sns")


class ValidationError(Exception):
    pass


def send_notification(bucket, key, error_message):
    """
    Send SNS notification when validation fails.
    """

    topic_arn = os.environ.get("SNS_TOPIC_ARN")

    if not topic_arn:
        print("SNS_TOPIC_ARN not configured. Skipping notification.")
        return

    # Limit error message size
    error_message = str(error_message)[:5000]

    message = f"""
CloudFormation Template Validation Failed

Bucket:
{bucket}

Object Key:
{key}

Validation Error:
{error_message}

The template was NOT copied to the validation folder.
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
        print(f"Failed to publish SNS notification: {str(e)}")


def run_command(tool_name, command):

    print(f"Running {' '.join(command)}")

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False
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

    # Run cfn-lint
    run_command(
        "cfn-lint",
        [
            "cfn-lint",
            template_file
        ]
    )

    # Run checkov
    run_command(
        "checkov",
        [
            "checkov",
            "-f",
            template_file,
            "--framework",
            "cloudformation",
            "--quiet"
        ]
    )


def lambda_handler(event, context):

    local_file = None

    try:

        print(f"Received event: {event}")

        bucket = event["bucket"]
        key = event["key"]

        filename = posixpath.basename(key)

        local_file = f"/tmp/{filename}"

        print(f"Downloading s3://{bucket}/{key}")

        # Download S3 template
        s3.download_file(
            bucket,
            key,
            local_file
        )

        print("Download successful")

        # Run validations
        validate_template(local_file)

        # Copy validated template
        validation_key = key.replace(
            "raw/",
            "validation/"
        )

        s3.copy_object(
            Bucket=bucket,
            CopySource={
                "Bucket": bucket,
                "Key": key
            },
            Key=validation_key
        )

        print(
            f"Validation successful. "
            f"Template copied to {validation_key}"
        )

        return {
            "statusCode": 200,
            "message": "Validation Successful",
            "source_key": key,
            "validation_key": validation_key
        }

    except ValidationError as e:

        print(f"Validation failed: {str(e)}")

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

        print(f"Unexpected error: {str(e)}")

        send_notification(
            bucket if 'bucket' in locals() else "Unknown",
            key if 'key' in locals() else "Unknown",
            str(e)
        )

        return {
            "statusCode": 500,
            "message": "Unexpected Error",
            "error": str(e)
        }

    finally:

        if local_file and os.path.exists(local_file):
            os.remove(local_file)
            print(f"Deleted temporary file {local_file}")
