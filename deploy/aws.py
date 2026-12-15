"""Deploy CodeGen OS from a local Docker image. Requires an authenticated AWS CLI."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

REGION = "eu-north-1"
NAME = "codegen-os-api"
ORIGIN = "https://symooomzip.github.io"
ROLE = NAME + "-role"
FUNCTION = ["--function-name", NAME]
AWS = shutil.which("aws") or shutil.which("aws.exe")
DOCKER = shutil.which("docker") or shutil.which("docker.exe")


def aws(*args, missing=None):
    proc = subprocess.run([AWS, *args, "--region", REGION, "--output", "json", "--no-cli-pager"],
                          text=True, capture_output=True)
    if proc.returncode:
        if missing and missing in proc.stderr:
            return None
        raise RuntimeError(proc.stderr.strip())
    return json.loads(proc.stdout) if proc.stdout.strip() else {}


def push():
    repo = aws("ecr", "describe-repositories", "--repository-names", NAME,
               missing="RepositoryNotFoundException")
    if repo:
        repo = repo["repositories"][0]
    else:
        repo = aws("ecr", "create-repository", "--repository-name", NAME)["repository"]
    policy = {"rules": [{"rulePriority": 1, "description": "Keep the newest image",
        "selection": {"tagStatus": "any", "countType": "imageCountMoreThan", "countNumber": 1},
        "action": {"type": "expire"}}]}
    aws("ecr", "put-lifecycle-policy", "--repository-name", NAME,
        "--lifecycle-policy-text", json.dumps(policy))
    uri = repo["repositoryUri"]
    auth = aws("ecr", "get-authorization-token")["authorizationData"][0]
    # A temporary Docker config outside the checkout avoids persisting the ECR token.
    with tempfile.TemporaryDirectory() as path:
        config = {"auths": {uri.split("/")[0]: {"auth": auth["authorizationToken"]}}}
        (Path(path) / "config.json").write_text(json.dumps(config), encoding="utf8")
        del config, auth
        subprocess.run([DOCKER, "tag", NAME + ":latest", uri + ":latest"], check=True)
        subprocess.run([DOCKER, "--config", path, "push", uri + ":latest"], check=True)
    print("Pushed image to ECR.", flush=True)


def environment(host):
    return json.dumps({"Variables": {"ALLOWED_HOST": host, "ALLOWED_ORIGIN": ORIGIN,
                                    "PORT": "8080"}})


def install(allow_uncapped=False):
    image = aws("ecr", "describe-images", "--repository-name", NAME,
                "--image-ids", "imageTag=latest")["imageDetails"][0]
    if image["imageManifestMediaType"] not in ("application/vnd.docker.distribution.manifest.v2+json",
                                                "application/vnd.oci.image.manifest.v1+json"):
        raise RuntimeError("Expected a single linux/amd64 image manifest")
    uri = image["registryId"] + ".dkr.ecr." + REGION + ".amazonaws.com/" + NAME + "@" + image["imageDigest"]
    role = aws("iam", "get-role", "--role-name", ROLE, missing="NoSuchEntity")
    if role is None:
        trust = {"Version": "2012-10-17", "Statement": [{
            "Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"},
            "Action": "sts:AssumeRole"}]}
        role = aws("iam", "create-role", "--role-name", ROLE,
                   "--assume-role-policy-document", json.dumps(trust))
        aws("iam", "attach-role-policy", "--role-name", ROLE, "--policy-arn",
            "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole")
        time.sleep(12)
    settings = ["--memory-size", "3008", "--timeout", "300"]
    existing = aws("lambda", "get-function-configuration", *FUNCTION, missing="ResourceNotFoundException")
    if not existing:
        aws("lambda", "create-function", *FUNCTION, "--role", role["Role"]["Arn"],
            "--architectures", "x86_64", "--package-type", "Image", "--code", "ImageUri="+uri,
            *settings, "--environment", environment("disabled.invalid"))
        aws("lambda", "wait", "function-active-v2", *FUNCTION)
    else:
        aws("lambda", "update-function-code", *FUNCTION, "--image-uri", uri)
        aws("lambda", "wait", "function-updated-v2", *FUNCTION)
    # Fail closed. Do not publish a URL if the account can't reserve one slot,
    # unless --allow-uncapped accepts the account-wide concurrency limit instead.
    try:
        aws("lambda", "put-function-concurrency", *FUNCTION, "--reserved-concurrent-executions", "1")
        reserved = aws("lambda", "get-function-concurrency", *FUNCTION)
        if reserved.get("ReservedConcurrentExecutions") != 1:
            raise RuntimeError("Concurrency cap not confirmed")
    except RuntimeError as error:
        if not allow_uncapped or "below its minimum value" not in str(error):
            raise
        print("No reserved slot available: the account concurrency limit applies.", flush=True)
    url = aws("lambda", "get-function-url-config", *FUNCTION, missing="ResourceNotFoundException")
    if not url:
        url = aws("lambda", "create-function-url-config", *FUNCTION,
                  "--auth-type", "NONE", "--invoke-mode", "BUFFERED")
    if url["AuthType"] != "NONE":
        raise RuntimeError("Refusing to change the authentication on an existing URL")
    host = url["FunctionUrl"].split("/")[2]
    aws("lambda", "update-function-configuration", *FUNCTION, *settings,
        "--environment", environment(host))
    aws("lambda", "wait", "function-updated-v2", *FUNCTION)
    policy = aws("lambda", "get-policy", *FUNCTION, missing="ResourceNotFoundException")
    ids = {st["Sid"] for st in json.loads(policy["Policy"])["Statement"]} if policy else set()
    for sid, action, extra in [
        ("public-url", "lambda:InvokeFunctionUrl", ["--function-url-auth-type", "NONE"]),
        ("url-only-invoke", "lambda:InvokeFunction", ["--invoked-via-function-url"])]:
        if sid not in ids:
            aws("lambda", "add-permission", *FUNCTION, "--statement-id", sid, "--principal", "*",
                "--action", action, *extra)
    print(url["FunctionUrl"] + "compare")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["push", "install"])
    parser.add_argument("--allow-uncapped", action="store_true",
                        help="publish even if AWS refuses the one-slot concurrency cap")
    args = parser.parse_args()
    if args.stage == "push":
        push()
    else:
        install(args.allow_uncapped)
