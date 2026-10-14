#This code Generate the CF template validate user prompt(e.g. if prompt is not related to CF generation then it retunr the error) , store 
#CF template in S3(/raw folder) and trigger the validation lambda and also able to read the user inputs like stack-name, environment and region
import os
import json
import re
import boto3

from datetime import datetime
from portkey_ai import Portkey

s3_client = boto3.client("s3")
lambda_client = boto3.client("lambda")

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
        else "us-east-1"
 )
    
def extract_template_filename(prompt):
    match = re.search(r'([A-Za-z0-9._-]+\.ya?ml)', prompt)
    return match.group(1) if match else None


def lambda_handler(event, context):
    portkey_api_key = os.getenv("PORTKEY_API_KEY")
    s3_bucket = os.getenv("CFN_BUCKET")

    if not portkey_api_key:
        return {
            "statusCode": 500,
            "body": "Missing PORTKEY_API_KEY environment variable"
        }

    if not s3_bucket:
        return {
            "statusCode": 500,
            "body": "Missing CFN_BUCKET environment variable"
        }

    try:
        body = json.loads(event.get("body", "{}"))
        prompt = body.get("prompt", "").strip()

        if not prompt:
            return {
                "statusCode": 400,
                "body": "Prompt is required"
            }

        portkey = Portkey(
            base_url="https://portkeygateway.perficient.com/v1",
            api_key=portkey_api_key
        )

        response = portkey.chat.completions.create(
            model="@aws-bedrock-use2/us.anthropic.claude-opus-4-6-v1",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an AWS CloudFormation template generator.\n"
                        "Generate AWS CloudFormation YAML templates only.\n"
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
                    "content": prompt
                }
            ],
            max_tokens=2048,
            temperature=0.3
        )

        yaml_content = response.choices[0].message.content.strip()

        # Reject non-CloudFormation requests
        if yaml_content.strip().upper() == "INVALID_REQUEST":
            return {
                "statusCode": 400,
                "headers": {
                     "Content-Type": "application/json"
                },
                "body": json.dumps({
                    "error": (
                        "Only AWS CloudFormation template generation "
                        "requests are supported."
                    )
                })
            }

        # Remove markdown fences if returned accidentally
        yaml_content = yaml_content.replace("```yaml", "")
        yaml_content = yaml_content.replace("```", "").strip()

        local_file = "/tmp/template.yaml"

        with open(local_file, "w") as f:
            f.write(yaml_content)

        template_file = extract_template_filename(prompt)
        stack_name = extract_stack_name(prompt)
        environment = extract_environment(prompt)
        region = extract_region(prompt)

        if not template_file:
            timestamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
            template_file = f"generated-template-{timestamp}.yaml"

        date_folder = datetime.utcnow().strftime("%Y/%m/%d")
        s3_key = f"raw/{date_folder}/{template_file}"

        s3_client.upload_file(
            local_file,
            s3_bucket,
            s3_key
        )
        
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
                     "error": (
                         "environment is required "
                         "(dev, qa, prod)"
                 )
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

        lambda_client.invoke(
            FunctionName="Validation-S3-Upload-Docker-Img",
            InvocationType="Event",
            Payload=json.dumps({
                "bucket": s3_bucket,
                "key": s3_key,
                "stack_name": stack_name,
                "environment": environment,
                "region": region
            })
        )

        return {
            "statusCode": 200,
            "headers": {
                "Content-Type": "application/json"
            },
            "body": json.dumps({
                "message": "Template generated successfully and Validation Lambda Triggered",
                "template_file": template_file,
                "s3_bucket": s3_bucket,
                "s3_key": s3_key,
                "stack_name": stack_name,
                "environment": environment,
                "region": region
            })
        }

    except Exception as e:
        return {
            "statusCode": 500,
            "body": json.dumps({
                "error": str(e)
            })
        }
