# Prerequisites
#
- EC2 Instance
- SNS Topic
- IAM user with Access Key and Secrete Key
- Role for EC2 instance to access ECR [if error occurs]
- Create a Lambda Function with Docker Container 

#
- Step-1 : Download src folder to Linux Machine and build the Docker Image for validation(cfn_lint and checkov) Lambda

  #docker build -t validation-lambda:v1 . 
#
- Upload validation-lambda:v1 Docker Image to ECR Repository [create a ECR Repository if not in place]
  
# Steps to upload a Docker Image in ECR Repository
#
- Step-2 : Check the user identity
  
  #aws sts get-caller-identity

- Expected output
  
  {
    "UserId": "AIDA4AKW6JKYIQGNMYT6C",
    "Account": "825352932016",
    "Arn": "arn:aws:iam::825352932016:user/praful"
  }
#
- Step-3 : If this output not generated then we need to configure the user Credetials
  
  #aws configure : Add Access key and secrete key
  
  #aws configure list : To check if already User configured or not
  
  #aws ecr describe-repositories --region us-east-1 : To check if this user able to reach ECR Repo or not 
- Most Probably IAM user can not reach to ECR Repo for that we need to add policy for IAM user [please refer inline-policy.json inside Validation-And-S3-Upload-Layer folder]
  
#
- Step-4 :  Login into ECR Repo
  
  #aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 825352932016.dkr.ecr.us-east-1.amazonaws.com

#
- Step-5 : Tag Docker Image to ECR Repo name [ECR Repo Name: genai]
  
  #docker tag validation-lambda:v1 825352932016.dkr.ecr.us-east-1.amazonaws.com/genai:v1

#
- Step-6 : Push Docker Image in ECR Repository
  
  #docker push 825352932016.dkr.ecr.us-east-1.amazonaws.com/genai:v1

# Repeat steps 1/5/6 after any code changes done
