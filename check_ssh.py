import paramiko
import sys

def check_remote():
    hostname = "dl.cs-smu.ca"
    username = "group1"
    password = "MERCURYSUCCESSsimilar5"
    
    print(f"Connecting to {username}@{hostname}...")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        ssh.connect(hostname, username=username, password=password, timeout=10)
        print("Connected successfully!")
        
        # Check GPU
        stdin, stdout, stderr = ssh.exec_command("nvidia-smi")
        print("\n=== GPU Info ===")
        print(stdout.read().decode())
        
        ssh.close()
    except Exception as e:
        print(f"Failed to connect: {e}")

if __name__ == "__main__":
    check_remote()
