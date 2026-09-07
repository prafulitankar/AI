# Container image for the CFN template validator Lambda.
# Uses the official AWS Lambda Python 3.12 base image so cfn-lint and checkov
# (too large for a 250 MB zip) fit within the 10 GB image limit.
FROM public.ecr.aws/lambda/python:3.12

# Install the validation tools into the image.
COPY requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

# Copy the handler code.
COPY handler.py ${LAMBDA_TASK_ROOT}/

# Lambda entry point: <file>.<function>
#CMD ["handler.handler"]
CMD ["handler.lambda_handler"]
