import paramiko
from scp import SCPClient
import os

def create_scp_client(ssh):
    return SCPClient(ssh.get_transport())

def deploy():
    hostname = "dl.cs-smu.ca"
    username = "group1"
    password = "MERCURYSUCCESSsimilar5"
    remote_dir = "Assignment4DSI"
    
    print(f"Connecting to {username}@{hostname}...")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        ssh.connect(hostname, username=username, password=password, timeout=10)
        print("Connected successfully! Setting up remote directory...")
        
        ssh.exec_command(f"mkdir -p ~/{remote_dir}")
        
        files_to_transfer = [
            "main.py",
            "model_wrapper.py",
            "data_generator.py",
            "sae.py",
            "interpret.py",
            "environment.yml",
            "requirements.txt",
            "README.md"
        ]
        
        # We also need to remove the apple silicon override from main.py before pushing
        # because the remote server is a Linux machine with an NVIDIA A100.
        with open("main.py", "r") as f:
            content = f.read()
        
        cleaned_content = content.replace('os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"', '# os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"')
        with open("main_remote.py", "w") as f:
            f.write(cleaned_content)
            
        print("Transferring files via SCP...")
        with create_scp_client(ssh) as scp:
            for file in files_to_transfer:
                if file == "main.py":
                    scp.put("main_remote.py", f"~/{remote_dir}/main.py")
                elif os.path.exists(file):
                    scp.put(file, f"~/{remote_dir}/{file}")
                    
        os.remove("main_remote.py")
        print("Transfer complete!")
        print(f"\nYour files are now securely on the server in ~/{remote_dir}/")
        
        # Checking Python availability
        stdin, stdout, stderr = ssh.exec_command("python3 --version")
        print(f"Remote Python version: {stdout.read().decode().strip()}")
        
        ssh.close()
    except Exception as e:
        print(f"Deployment failed: {e}")

if __name__ == "__main__":
    deploy()
