# CodeGen OS on AWS Lambda

GitHub Pages hosts the desktop. Recorded examples run entirely in the browser. Only a visitor who clicks **Generate both** on the live site sends a prompt to the configured Function URL.

## Build

Run from the repository root with Docker Desktop in Linux mode, Python and a signed-in AWS CLI. No credentials belong in the image, the HTML or the repository.

```sh
docker buildx build --platform linux/amd64 --provenance=false --sbom=false --load -t codegen-os-api:latest -f deploy/Dockerfile .
python deploy/aws.py push
python deploy/aws.py install
```

The Dockerfile pins the base model revision, checks the weights against SHA-256 and includes the checkpoint and adapter for offline inference. To reuse a verified local copy, add `--build-context download=/path/to/base` with `config.json` and `pytorch_model.bin` in that directory. The public Salesforce checkpoint is downloaded only during a normal build. A cold start after idle still needs to import PyTorch and load the model from disk.

## Operation

The deployment targets `eu-north-1`, 3,008 MB RAM and a 300-second timeout (the first cold start after a new image can take over 90 s). The Web Adapter connects to the Python server on port 8080 and checks `/health`. The local default is 127.0.0.1:8765. The server accepts JSON on `/compare` with exact Host and Origin checks. Pages uses the origin `https://symooomzip.github.io` without a path. CORS is handled in Python. The URL is public, and the origin check is not authentication.

The installer stops before enabling public access if AWS refuses reserved concurrency of one. New accounts with a total limit of 10 cannot reserve it; `python deploy/aws.py install --allow-uncapped` then publishes under the account-wide limit, so set an AWS budget alert. After a successful install, set `FUNCTION_URL` in `index.html` to the printed HTTPS endpoint ending in `/compare`. Keep it empty when the API is offline. Test a 16-token prompt before sharing the link. Each pass accepts up to 400 new tokens, but long answers can hit the timeout. Prompts are limited to 800 characters and the formatted input to 256 tokens.

## Stop and resume

Suspend invocations while keeping the URL and image:

```sh
aws lambda put-function-concurrency --region eu-north-1 --function-name codegen-os-api --reserved-concurrent-executions 0
```

Use the same command with `1` to resume. To remove the public URL instead, run `aws lambda delete-function-url-config --region eu-north-1 --function-name codegen-os-api` and clear the endpoint in the site.

[Reserved concurrency](https://docs.aws.amazon.com/lambda/latest/dg/configuration-concurrency.html) limits simultaneous work. It does not cap monthly spending. [Compute and requests](https://aws.amazon.com/lambda/pricing/), logs and [ECR storage](https://aws.amazon.com/ecr/pricing/) may incur charges. The dedicated ECR repository keeps the newest image. Older images can take [up to 24 hours](https://docs.aws.amazon.com/AmazonECR/latest/userguide/LifecyclePolicies.html) to expire. Storage continues when the function is suspended.
