#This code Generate the CF template validate user prompt(e.g. if prompt is not related to CF generation then it retunr the error) , store 
#CF template in S3(/raw folder) and trigger the validation lambda and also able to read the user inputs like template-name,stack-name,environment 
#region and Operation(e.g.: create/update/delete)
import os
import json
import re
import boto3

from datetime import datetime
from portkey_ai import Portkey


s3_client = boto3.client("s3")
lambda_client = boto3.client("lambda")
cf = boto3.client("cloudformation")


def extract_stack_name(prompt):
    match = re.search(
        r"stack_name\s*:\s*([A-Za-z0-9\-]+)",
        prompt,
        re.IGNORECASE
    )
    return match.group(1) if match else None


def extract_environment(prompt):
    match = re.search(
        r"environment\s*:\s*(dev|qa|prod)",
        prompt,
        re.IGNORECASE
    )
    return match.group(1).lower() if match else None


def extract_region(prompt):
    match = re.search(
        r"region\s*:\s*([a-z]{2}-[a-z]+-\d+)",
        prompt,
        re.IGNORECASE
    )

    return (
        match.group(1).lower()
        if match
        else "ap-south-1"
    )


def extract_operation(prompt):
    match = re.search(
        r"operation\s*:\s*(create|update|delete)",
        prompt,
        re.IGNORECASE
    )

    return (
        match.group(1).lower()
        if match
        else "create"
    )


def extract_template_filename(prompt):
    match = re.search(
        r"([A-Za-z0-9._-]+\.ya?ml)",
        prompt
    )
    return match.group(1) if match else None


def get_existing_template(stack_name, region):
    cf = boto3.client(
        "cloudformation",
        region_name=region
    )
    response = cf.get_template(
    StackName=stack_name
)
    return response["TemplateBody"]

def lambda_handler(event, context):

    portkey_api_key = os.getenv("PORTKEY_API_KEY")
    s3_bucket = os.getenv("CFN_BUCKET")

    if not portkey_api_key:
        return {
            "statusCode": 500,
            "body": json.dumps({
                "error": "Missing PORTKEY_API_KEY environment variable"
            })
        }

    if not s3_bucket:
        return {
            "statusCode": 500,
            "body": json.dumps({
                "error": "Missing CFN_BUCKET environment variable"
            })
        }

    try:

        body = json.loads(event.get("body", "{}"))
        prompt = body.get("prompt", "").strip()

        if not prompt:
            return {
                "statusCode": 400,
                "body": json.dumps({
                    "error": "Prompt is required"
                })
            }
        
        stack_name = extract_stack_name(prompt)
        environment = extract_environment(prompt)
        region = extract_region(prompt)
        operation = extract_operation(prompt)

        existing_template = None

        if operation == "update":

            try:

                existing_template = get_existing_template(
                    stack_name,
                    region
         )

                print(
                    f"Fetched existing template for {stack_name}"
         )

            except Exception as e:

                print(
                    f"Unable to fetch existing template: {str(e)}"
        )

                raise

        # DELETE request
        if operation == "delete":

            lambda_client.invoke(
                FunctionName=os.environ[
                    "DEPLOYMENT_LAMBDA_NAME"
                ],
                InvocationType="Event",
                Payload=json.dumps({
                    "stack_name": stack_name,
                    "environment": environment,
                    "region": region,
                    "operation": operation
                })
    )

            return {
                "statusCode": 200,
                "body": json.dumps({
                "message": "Delete request submitted",
                "stack_name": stack_name,
                "operation": "delete"
        })
    }
        

        portkey = Portkey(
            base_url="https://portkeygateway.perficient.com/v1",
            api_key=portkey_api_key
        )

        # Build final prompt

        if operation == "update":

            final_prompt = f"""
        Existing CloudFormation Template:

        {existing_template}

        User Requested Change:

        {prompt}

        Instructions:

        1. Modify ONLY the requested change.
        2. Preserve all existing resources.
        3. Preserve all Logical IDs.
        4. Do not recreate VPCs.
        5. Do not recreate Subnets.
        6. Do not recreate Route Tables.
        7. Do not recreate Security Groups.
        8. Do not recreate resources that already exist.
        9. Do not rename Logical IDs.
        10. Return only valid CloudFormation YAML.
        """

        else:

            final_prompt = prompt

        response = portkey.chat.completions.create(
            model="@aws-bedrock-use2/us.anthropic.claude-opus-4-6-v1",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an AWS CloudFormation template generator.\n"
                        "Generate AWS CloudFormation YAML templates only.\n"
                        "For UPDATE operations:\n"
                        "Preserve all existing resources.\n"
                        "Preserve all Logical IDs.\n"
                        "Do not recreate existing resources.\n"
                        "Do not generate a new template from scratch.\n"
                        "Only apply the requested change.\n"
                        "Return only YAML.\n"
                        "Do not use markdown code blocks.\n"
                        "Do not include explanations, comments, or additional text.\n\n"
                        "If the user's request is not asking for an AWS "
                        "CloudFormation template, AWS infrastructure, or AWS "
                        "resource provisioning, respond with exactly:\n"
                        "INVALID_REQUEST"
                    )
                },
                {
                    "role": "user",
                    "content": final_prompt
                }
            ],
            max_tokens=4096,
            temperature=0.3
        )

        yaml_content = response.choices[0].message.content.strip()

        if yaml_content.upper() == "INVALID_REQUEST":
            return {
                "statusCode": 400,
                "body": json.dumps({
                    "error": (
                        "Only AWS CloudFormation template "
                        "generation requests are supported."
                    )
                })
            }

        yaml_content = yaml_content.replace(
            "```yaml",
            ""
        )

        yaml_content = yaml_content.replace(
            "```",
            ""
        ).strip()

        stack_name = extract_stack_name(prompt)
        environment = extract_environment(prompt)
        region = extract_region(prompt)
        operation = extract_operation(prompt)
        template_file = extract_template_filename(prompt)

        if not stack_name:
            return {
                "statusCode": 400,
                "body": json.dumps({
                    "error": "stack_name is required"
                })
            }

        if not environment:
            return {
                "statusCode": 400,
                "body": json.dumps({
                    "error":
                    "environment is required (dev, qa, prod)"
                })
            }

        VALID_REGIONS = [
            "ap-south-1",
            "us-east-1",
            "us-west-2",
            "eu-west-1"
        ]

        if region not in VALID_REGIONS:
            return {
                "statusCode": 400,
                "body": json.dumps({
                    "error": f"Invalid region: {region}"
                })
            }

        VALID_OPERATIONS = [
            "create",
            "update",
            "delete"
        ]

        if operation not in VALID_OPERATIONS:
            return {
                "statusCode": 400,
                "body": json.dumps({
                    "error": f"Invalid operation: {operation}"
                })
            }

        if not template_file:
            timestamp = datetime.utcnow().strftime(
                "%Y%m%d-%H%M%S"
            )

            template_file = (
                f"generated-template-{timestamp}.yaml"
            )

        local_file = "/tmp/template.yaml"

        with open(
            local_file,
            "w",
            encoding="utf-8"
        ) as f:
            f.write(yaml_content)

        date_folder = datetime.utcnow().strftime(
            "%Y/%m/%d"
        )

        s3_key = (
            f"raw/{date_folder}/{template_file}"
        )

        s3_client.upload_file(
            local_file,
            s3_bucket,
            s3_key
        )

        validation_payload = {
            "bucket": s3_bucket,
            "key": s3_key,
            "stack_name": stack_name,
            "environment": environment,
            "region": region,
            "operation": operation
        }

        lambda_client.invoke(
            FunctionName="Validation-S3-Upload-Docker-Img",
            InvocationType="Event",
            Payload=json.dumps(validation_payload)
        )

        return {
            "statusCode": 200,
            "headers": {
                "Content-Type": "application/json"
            },
            "body": json.dumps({
                "message":
                    "Template generated successfully and Validation Lambda triggered",
                "template_file": template_file,
                "s3_bucket": s3_bucket,
                "s3_key": s3_key,
                "stack_name": stack_name,
                "environment": environment,
                "region": region,
                "operation": operation
            })
        }

    except Exception as e:

        return {
            "statusCode": 500,
            "body": json.dumps({
                "error": str(e)
            })
        }
