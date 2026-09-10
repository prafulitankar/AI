#This is the working python code which can be generate the CF template store CF template in S3 bucket(/raw folder) and Trigger the Next Lambda for CF Template Validation
import os
import json
import re
import boto3
import pydantic
import pydantic_core
from jiter import jiter
from portkey_ai import Portkey
from datetime import datetime

s3_client = boto3.client("s3")
lambda_client = boto3.client("lambda")

def lambda_handler(event, context):
    portkey_api_key = os.environ.get("PORTKEY_API_KEY")
    s3_bucket = os.environ.get("CFN_BUCKET")

    if not portkey_api_key:
        return {
            "statusCode": 500,
            "body": "Missing PORTKEY_API_KEY in environment variables"
        }
    if not s3_bucket:
        return {
            "statusCode": 500,
            "body": "Missing CFN_BUCKET environment variable"
        }

    try:
        body = json.loads(event.get("body", "{}"))
    except Exception:
        return {
            "statusCode": 400,
            "body": "Invalid JSON in request body"
        }

    prompt_text = body.get("prompt")
    if not prompt_text or not prompt_text.strip():
        return {
            "statusCode": 400,
            "body": "Missing or empty 'prompt' in event payload. Please provide a meaningful prompt."
        }

    portkey = Portkey(
        base_url="https://portkeygateway.perficient.com/v1",
        api_key=portkey_api_key
    )

    try:
        response = portkey.chat.completions.create(
            model="@aws-bedrock-use2/us.anthropic.claude-opus-4-6-v1",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that generates AWS CloudFormation templates in YAML format. Do not wrap the output in markdown fences."},
                {"role": "user", "content": prompt_text}
            ],
            max_tokens=2048,
            temperature=0.3
        )

        reply = response.choices[0].message.content

        # Strip markdown fences if present
        reply = re.sub(r"^```[a-zA-Z]*\n?", "", reply)   # remove opening fence
        reply = re.sub(r"\n?```$", "", reply)            # remove closing fence
        yaml_content = reply.strip()

        # Save to /tmp
        yaml_file_path = "/tmp/template.yaml"
        with open(yaml_file_path, "w") as f:
            f.write(yaml_content)

        # Build S3 key path
        date_folder = datetime.utcnow().strftime("%Y/%m/%d")
        timestamp = datetime.utcnow().strftime("%H%M%S")
        key_name = f"raw/{date_folder}/generated-template-{timestamp}-{context.aws_request_id}.yaml"

        # Upload to S3
        s3_client.upload_file(yaml_file_path, s3_bucket, key_name)
        
        # Invoke validation Lambda
        lambda_client.invoke(
            FunctionName="Validation-S3-Upload-Docker-Img", # Lambda 2 name
            InvocationType="Event", # async
            Payload=json.dumps({
                 "bucket": s3_bucket,
                 "key": key_name
            })
        )
        
        return {
            "statusCode": 200,
            "headers": {
                "Content-Type": "application/json"
            },
            "body": json.dumps({
                "message": "Template Generated and stored in S3 bucket,Validation-S3-Upload-Docker-Img Trigger successfully by Lambda POC-GEN-AI",
                "s3_path": s3_bucket,
                "s3_key": key_name
            })
        }


    except Exception as e:
        return {
            "statusCode": 500,
            "body": f"Error: {str(e)}"
        }
