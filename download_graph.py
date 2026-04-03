import paramiko
from scp import SCPClient

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect("dl.cs-smu.ca", username="group1", password="MERCURYSUCCESSsimilar5", timeout=10)
scp = SCPClient(ssh.get_transport())
try:
    scp.get("~/Assignment4DSI/sae_metrics.png", "sae_metrics.png")
    print("Graph downloaded!")
except Exception as e:
    print(f"Failed: {e}")
scp.close()
ssh.close()
