# AWS Deployment (EC2 GPU)

This guide deploys the full stack (backend + frontend + Prometheus +
Grafana + DCGM exporter) to a single `g4dn.xlarge` EC2 instance using Docker
Compose. It assumes an AWS account, an SSH key pair, and an administrator
CIDR range to restrict SSH access.

Every placeholder below (`<...>`) must be replaced with your own values.
No account IDs, credentials, or overly broad IAM policies are included in
this repository — you must create these yourself, scoped to your account.

## 1. Launch the EC2 instance

```bash
aws ec2 run-instances \
  --image-id <DEEP-LEARNING-AMI-GPU-PYTORCH-UBUNTU-22.04-AMI-ID> \
  --instance-type g4dn.xlarge \
  --key-name <YOUR-KEY-PAIR-NAME> \
  --security-group-ids <SECURITY-GROUP-ID> \
  --subnet-id <SUBNET-ID> \
  --iam-instance-profile Name=<INSTANCE-PROFILE-NAME> \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=100,VolumeType=gp3}' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=construction-safety-monitor}]'
```

Look up the current AMI ID for your region rather than hard-coding one —
AWS publishes new Deep Learning AMI (DLAMI) versions regularly:

```bash
aws ec2 describe-images \
  --owners amazon \
  --filters "Name=name,Values=Deep Learning AMI GPU PyTorch*Ubuntu 22.04*" \
  --query 'sort_by(Images, &CreationDate)[-1].[ImageId,Name]' \
  --output table
```

`g4dn.xlarge` provides one NVIDIA T4 GPU (16 GB), 4 vCPUs, and 16 GB RAM —
sufficient for one or two concurrent camera streams at YOLOv8n/s scale with
TensorRT. Scale up (`g4dn.2xlarge`+) or shard cameras across instances for
more streams.

## 2. Security group

Restrict SSH to your administrator CIDR; only expose HTTP/HTTPS (fronted by
NGINX) to your intended users. Do not open Prometheus (9090), Grafana
(3000), or the raw backend port (8000) to the public internet — access
those over SSH tunneling or a VPN instead.

```bash
aws ec2 create-security-group \
  --group-name construction-safety-sg \
  --description "Construction Safety Monitor" \
  --vpc-id <VPC-ID>

aws ec2 authorize-security-group-ingress \
  --group-id <SECURITY-GROUP-ID> \
  --protocol tcp --port 22 --cidr <YOUR-ADMIN-IP>/32

aws ec2 authorize-security-group-ingress \
  --group-id <SECURITY-GROUP-ID> \
  --protocol tcp --port 80 --cidr 0.0.0.0/0

aws ec2 authorize-security-group-ingress \
  --group-id <SECURITY-GROUP-ID> \
  --protocol tcp --port 443 --cidr 0.0.0.0/0
```

Replace `0.0.0.0/0` on 80/443 with your users' actual CIDR ranges if the
dashboard should not be public.

## 3. IAM instance profile (least privilege)

Never put AWS access keys in `.env` or the container image. Attach an
instance profile so the backend picks up credentials automatically via the
EC2 metadata service. The policy below only allows writing/reading objects
under one bucket prefix — copy `scripts/../deploy` is not involved, this is
a standalone JSON template:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "SafetyAlertSnapshotsReadWrite",
      "Effect": "Allow",
      "Action": ["s3:PutObject", "s3:GetObject"],
      "Resource": "arn:aws:s3:::<YOUR-BUCKET-NAME>/<YOUR-ALERT-PREFIX>/*"
    },
    {
      "Sid": "SafetyAlertBucketListPrefix",
      "Effect": "Allow",
      "Action": "s3:ListBucket",
      "Resource": "arn:aws:s3:::<YOUR-BUCKET-NAME>",
      "Condition": {
        "StringLike": { "s3:prefix": "<YOUR-ALERT-PREFIX>/*" }
      }
    }
  ]
}
```

```bash
aws iam create-role --role-name construction-safety-role \
  --assume-role-policy-document file://ec2-trust-policy.json

aws iam put-role-policy --role-name construction-safety-role \
  --policy-name s3-alert-snapshots \
  --policy-document file://iam-policy-above.json

aws iam create-instance-profile --instance-profile-name construction-safety-profile
aws iam add-role-to-instance-profile \
  --instance-profile-name construction-safety-profile \
  --role-name construction-safety-role
```

Use `construction-safety-profile` as `<INSTANCE-PROFILE-NAME>` in step 1.

## 4. Install Docker, Compose, and validate the GPU stack

SSH in (`ssh -i <key>.pem ubuntu@<EC2-PUBLIC-IP>`), then:

```bash
# Deep Learning AMI ships NVIDIA drivers already — validate them:
nvidia-smi

# Docker + Compose plugin (skip if the DLAMI already includes them):
sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
sudo usermod -aG docker $USER   # log out/in for this to take effect

# NVIDIA Container Toolkit (lets Docker containers see the GPU):
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Validate the toolkit end-to-end:
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

DCGM Exporter (GPU metrics for Grafana) runs as its own container via
`deploy/docker-compose.gpu.yml` — no separate host install needed beyond
the NVIDIA Container Toolkit above.

## 5. Deploy the application

```bash
git clone https://github.com/sarathdunna/construction-safety-monitor1.git construction-safety-monitor
cd construction-safety-monitor
sudo mkdir -p /opt/construction-safety-monitor
sudo cp -r . /opt/construction-safety-monitor
cd /opt/construction-safety-monitor

cp backend/.env.example backend/.env
# Edit backend/.env:
#   VIDEO_SOURCE=rtsp://... (or your camera)
#   DEVICE=cuda:0
#   PPE_MODEL_PATH=models/ppe.pt   (after training — see docs/model-training.md)
#   S3_BUCKET=<your-bucket>        (matches the IAM policy prefix above)

docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.gpu.yml up -d --build
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.gpu.yml ps
```

Optionally install the systemd unit so the stack restarts on reboot:

```bash
sudo cp deploy/systemd/construction-safety.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now construction-safety.service
```

## 6. Endpoints

```
Dashboard     : http://<EC2-PUBLIC-IP>/
API docs      : http://<EC2-PUBLIC-IP>/docs      (proxied by NGINX)
Prometheus    : ssh -L 9090:localhost:9090 ubuntu@<EC2-PUBLIC-IP>, then http://localhost:9090
Grafana       : ssh -L 3000:localhost:3000 ubuntu@<EC2-PUBLIC-IP>, then http://localhost:3000
```

## 7. DNS and TLS (production follow-up)

1. Point an `A`/`ALIAS` record at the instance's Elastic IP (allocate one so
   the address survives instance stop/start).
2. Obtain a certificate — either an ALB + ACM certificate in front of the
   instance, or `certbot --nginx` directly on the box if serving NGINX
   without a load balancer. Do not terminate TLS with a self-signed
   certificate in production.
3. Update the NGINX config (`deploy/nginx/nginx.conf`) to listen on 443 with
   the certificate, and redirect 80 -> 443.
4. Update `CORS_ORIGINS` in `backend/.env` to your final domain instead of
   `*`.

## 8. Cost, privacy, retention, and safety considerations

- **Cost**: `g4dn.xlarge` is billed per hour while running; stop (not just
  disconnect from) the instance when not actively monitoring to avoid
  ongoing charges. S3 storage/requests for alert snapshots and data
  transfer are billed separately — set an S3 lifecycle policy to expire old
  snapshots (see below) rather than retaining them indefinitely.
- **Privacy**: this system processes video of workers, which may be subject
  to workplace surveillance, biometric, or data-protection regulations in
  your jurisdiction. Inform workers that cameras feed an automated PPE
  monitoring system, restrict dashboard/API access to authorized personnel
  (put it behind a VPN or authentication — none is implemented in Phase 1),
  and avoid storing raw video beyond what alerting requires.
- **Retention**: configure an S3 lifecycle rule to expire objects under your
  alert prefix after a defined period (e.g. 30-90 days) unless a longer
  period is required for incident investigation or compliance:
  ```bash
  aws s3api put-bucket-lifecycle-configuration --bucket <YOUR-BUCKET-NAME> \
    --lifecycle-configuration '{"Rules":[{"ID":"expire-alert-snapshots","Filter":{"Prefix":"<YOUR-ALERT-PREFIX>/"},"Status":"Enabled","Expiration":{"Days":90}}]}'
  ```
- **Safety**: this system is decision support only. It has not been
  certified as a safety device, has known failure modes (occlusion, model
  false negatives, single-frame evaluation — see
  `docs/model-training.md` and `app/ppe_logic.py`), and must not replace
  site safety officers, physical controls, or existing compliance
  procedures. Validate any PPE model against your specific site before
  relying on its alerts operationally.
