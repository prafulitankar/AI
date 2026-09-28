#This Lambda able to deploy the stack in Dev env only but not wait until stack completed and not able to check the stack status 
#like update_complete , Rollback_completed, Failed etc, It took the input from validation Lambda in form of "bucket": "prft-gen-ai-praful",
#"validation_key": "validation/2026/09/28/dev8-vpc.yaml","stack_name": "dev-8-vpc-stack","environment": "dev","region": "ap-south-1"
#It works with the Validation Lambda Version : https://github.com/prafulitankar/AI/blob/main/Layer/Validation-And-S3-Upload-Layer/src/handler.py
#Note if no region provided it will take us-east-1 by default
import os
import json
import time
import uuid
import boto3

from botocore.exceptions import ClientError

cf = None
sns = boto3.client("sns")

APPROVAL_TOPIC_ARN = os.environ["APPROVAL_TOPIC_ARN"]
DEPLOYMENT_STATUS_TOPIC_ARN = os.environ["DEPLOYMENT_STATUS_TOPIC_ARN"]

APPROVAL_REQUIRED_ENVS = ["qa", "prod"]


def send_approval_notification(
    stack_name,
    environment,
    bucket,
    validation_key,
    change_set_name
):
    sns.publish(
        TopicArn=APPROVAL_TOPIC_ARN,
        Subject=f"Approval Required - {stack_name}",
        Message=f"""
CloudFormation Deployment Approval Required

Stack Name: {stack_name}
Environment: {environment}
Template: s3://{bucket}/{validation_key}
Change Set: {change_set_name}

Please review and approve deployment.
"""
    )


def send_deployment_status(
    status,
    stack_name,
    message
):
    sns.publish(
        TopicArn=DEPLOYMENT_STATUS_TOPIC_ARN,
        Subject=f"Deployment Status - {status}",
        Message=f"""
Stack Name: {stack_name}

Status: {status}

Details:
{message}
"""
    )


def stack_exists(stack_name):
    try:
        response = cf.describe_stacks(
            StackName=stack_name
        )

        status = response["Stacks"][0]["StackStatus"]

        if status == "DELETE_COMPLETE":
            return False

        return True

    except ClientError as e:
        if "does not exist" in str(e):
            return False
        raise


def create_stack(
    stack_name,
    template_url
):
    response = cf.create_stack(
        StackName=stack_name,
        TemplateURL=template_url,
        Capabilities=[
            "CAPABILITY_IAM",
            "CAPABILITY_NAMED_IAM",
            "CAPABILITY_AUTO_EXPAND"
        ]
    )

    return response["StackId"]


def create_change_set(
    stack_name,
    template_url
):
    change_set_name = (
        f"changeset-{uuid.uuid4().hex[:8]}"
    )

    response = cf.create_change_set(
        StackName=stack_name,
        ChangeSetName=change_set_name,
        ChangeSetType="UPDATE",
        TemplateURL=template_url,
        Capabilities=[
            "CAPABILITY_IAM",
            "CAPABILITY_NAMED_IAM",
            "CAPABILITY_AUTO_EXPAND"
        ]
    )

    return (
        response["Id"],
        change_set_name
    )


def wait_for_change_set(
    stack_name,
    change_set_name
):
    timeout = 300
    start_time = time.time()

    while True:

        response = cf.describe_change_set(
            StackName=stack_name,
            ChangeSetName=change_set_name
        )

        status = response["Status"]

        print(f"Change Set Status: {status}")

        if status == "CREATE_COMPLETE":
            return response

        if status == "FAILED":

            reason = response.get(
                "StatusReason",
                ""
            )

            if "didn't contain changes" in reason:
                return None

            raise Exception(reason)

        if (time.time() - start_time) > timeout:
            raise Exception(
                "Timed out waiting for Change Set"
            )

        time.sleep(5)


def execute_change_set(
    stack_name,
    change_set_name
):
    return cf.execute_change_set(
        StackName=stack_name,
        ChangeSetName=change_set_name
    )


def lambda_handler(event, context):

    global cf

    stack_name = "UNKNOWN"

    try:

        print("Received Event:")
        print(json.dumps(event))

        required_fields = [
            "bucket",
            "validation_key",
            "stack_name",
            "environment"
        ]

        missing_fields = [
            field
            for field in required_fields
            if not event.get(field)
        ]

        if missing_fields:
            raise Exception(
                "Missing required fields: "
                + ", ".join(missing_fields)
            )

        bucket = event["bucket"]
        validation_key = event["validation_key"]
        stack_name = event["stack_name"]

        environment = (
            event["environment"]
            .lower()
            .strip()
        )

        region = event.get(
            "region",
            "us-east-1"
        )

        cf = boto3.client(
            "cloudformation",
            region_name=region
        )

        template_url = (
            f"https://{bucket}.s3.amazonaws.com/"
            f"{validation_key}"
        )

        print(f"Stack Name = {stack_name}")
        print(f"Environment = {environment}")
        print(f"Region = {region}")
        print(f"Template URL = {template_url}")

        #
        # New Stack
        #
        if not stack_exists(stack_name):

            if environment == "dev":

                send_deployment_status(
                    "DEPLOYMENT_STARTED",
                    stack_name,
                    f"Creating stack in {region}"
                )

                stack_id = create_stack(
                    stack_name,
                    template_url
                )

                return {
                    "statusCode": 200,
                    "status": "STACK_CREATION_STARTED",
                    "stack_id": stack_id
                }

            raise Exception(
                f"Stack {stack_name} does not exist. "
                "Deploy to dev first."
            )

        #
        # Existing Stack Update
        #
        change_set_id, change_set_name = (
            create_change_set(
                stack_name,
                template_url
            )
        )

        changes = wait_for_change_set(
            stack_name,
            change_set_name
        )

        if changes is None:

            send_deployment_status(
                "NO_CHANGES",
                stack_name,
                "No changes detected"
            )

            return {
                "statusCode": 200,
                "status": "NO_CHANGES"
            }

        #
        # QA / PROD Approval
        #
        if environment in APPROVAL_REQUIRED_ENVS:

            send_approval_notification(
                stack_name,
                environment,
                bucket,
                validation_key,
                change_set_name
            )

            return {
                "statusCode": 200,
                "status": "WAITING_FOR_APPROVAL",
                "change_set_name": change_set_name,
                "change_set_id": change_set_id
            }

        #
        # DEV Auto Deploy
        #
        send_deployment_status(
            "DEPLOYMENT_STARTED",
            stack_name,
            f"Executing Change Set {change_set_name}"
        )

        execute_change_set(
            stack_name,
            change_set_name
        )

        return {
            "statusCode": 200,
            "status": "DEPLOYMENT_STARTED",
            "change_set_name": change_set_name,
            "change_set_id": change_set_id
        }

    except Exception as e:

        print(f"Deployment failed: {str(e)}")

        try:
            send_deployment_status(
                "DEPLOYMENT_FAILED",
                stack_name,
                str(e)
            )
        except Exception:
            pass

        return {
            "statusCode": 500,
            "status": "FAILED",
            "error": str(e)
        }
