### Setting up KubeAI: 
This tutorial explains how to deploy KubeAI on a small-scale Kubernetes cluster. It includes Calico as the network plugin and model storage as the storage provisioner. Large language models, such as Qwen2.5-Coder-32B-Instruct and Llama-3.1-Nemotron-70B, are stored on locally backed persistent volumes and deployed through KubeAI with Helm charts. The setup is optimized for high-performance GPU and CPU based inference, leveraging vLLM or Ollama for efficient and accelerated LLM serving. This also enables distributed and optimized model serving. The Open WebUI is secured via Kong Ingress and provides an accessible interface with integrated user authentication. 

### My Hardware setup: 
My setup is based on OS / kernel: Ubuntu 24.04.2 LTS, kernel 6.8.0-85-generic 
Motherboard: ASRock X99 Professional Gaming i7 
CPU: Intel Core i7-6850K (Broadwell-E) 
3 × NVIDIA GeForce GTX 1080 Ti 11GB (GP102)  
62 GB RAM: CPU memory 

### My Software Setup: 
Ubuntu 24.04.02 with: 
Containerd 2.0.0 -> it was difficult to find a working container engine, for now containerd seems to work good. 
Kubernetes 1.31 -> Setting up K8s and k8s command line tools. 
Using local memory for the persistent volume claims (PVCs) -> as storage provides for managing AI models 
Nvidia GPU Operator to make GPUs available to notebooks. 

### Software Installation: 
This section gives a brief summary of the commands used for installation and references to the related documentation. 

## Preparation:  
Commands: 
Create /etc/sysctl.d/kubeflow.conf and insert 
cat <<EOF | sudo tee /etc/sysctl.d/kubeflow.conf 
fs.inotify.max_user_instances = 1280 
fs.inotify.max_user_watches = 655360 
EOF 
 

According to https://kubernetes.io/docs/setup/production-environment/container-runtimes/#install-and-configure-prerequisites, load required kernel modules and enable bridging and forwarding. 

 
commands: 
cat <<EOF | sudo tee /etc/sysctl.d/k8s.conf 
net.ipv4.ip_forward = 1 
EOF 
 
## Apply sysctl params without reboot 
sudo sysctl --system 
 
 
## Install containerd 

Commands:  
sudo apt-get update 
sudo apt-get install ca-certificates curl 
sudo install -m 0755 -d /etc/apt/keyrings 
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc 
sudo chmod a+r /etc/apt/keyrings/docker.asc 
 

 

 
## Add the repository to Apt sources: 
echo \ 
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu \ 
  $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \ 
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null 
sudo apt-get update 
sudo apt-get install containerd.io 
 

 

## Install Kubernetes 
Kubeflow 1.9.1 is tested with 1.31. 

Since we use Ubuntu with systemd, configure containerd to use systemd cgroup driver, see https://kubernetes.io/docs/setup/production-environment/container-runtimes/#containerd: 

Command: 
 sudo su 
  containerd config default > /etc/containerd/config.toml 
  exit 
 

and restart `containerd``: sudo systemctl restart containerd 

 afterwards install Kubernetes. 

 

## Prepare the software repositories 

Command: 
sudo apt-get update 
sudo apt-get install -y apt-transport-https ca-certificates curl gpg 
curl -fsSL https://pkgs.k8s.io/core:/stable:/v1.31/deb/Release.key | sudo gpg --dearmor -o /etc/apt/keyrings/kubernetes-apt-keyring.gpg 
 

 

## Install Kubernetes command line tools 
Install version 1.31 

Command: 
# This overwrites any existing configuration in /etc/apt/sources.list.d/kubernetes.list 
echo 'deb [signed-by=/etc/apt/keyrings/kubernetes-apt-keyring.gpg] https://pkgs.k8s.io/core:/stable:/v1.31/deb/ /' | sudo tee /etc/apt/sources.list.d/kubernetes.list 
 
sudo apt-get update 
sudo apt-get install -y kubelet kubeadm kubectl 
sudo apt-mark hold kubelet kubeadm kubectl 
 
Set the packages to hold to avoid upgrades. 

 

## Init the Cluster and install the Network Plugin Calico 

Note, that the master role is removed for our single node cluster, so that pods are scheduled in the master, too. 

Command: 
sudo kubeadm init --pod-network-cidr=192.168.0.0/16 --kubernetes-version="1.31" 
 
mkdir -p $HOME/.kube  
sudo cp -i /etc/kubernetes/admin.conf $HOME/.kube/config 
sudo chown $(id -u):$(id -g) $HOME/.kube/config 
 
kubectl create -f https://raw.githubusercontent.com/projectcalico/calico/v3.29.0/manifests/tigera-operator.yaml 
curl https://raw.githubusercontent.com/projectcalico/calico/v3.29.0/manifests/custom-resources.yaml -O 
kubectl create -f custom-resources.yaml 
kubectl taint nodes --all node-role.kubernetes.io/master- 
kubectl taint nodes --all node-role.kubernetes.io/control-plane:NoSchedule- 
 
We also increase number if maximum pods from 110 to 200 in /etc/systemd/system/kubelet.service.d/10-kubeadm.conf and add --max-pods=243 to ExexStart since Kubeflow schedules pods for any user logged in once. 

 

### Preparatio 2: 

This guide explains how to set up a Persistent Volume Claim (PVC) for model storage in Kubernetes, mount it to a debug pod, and clone a large model repository into the mounted volume. The LLMs from Huggingface will be stored to Local Storage (Persistent Volume Claim (PVC)). 

## Create pvc-llms.yaml file: nano pvc-llms.yaml 
Add these lines to create a PVC 

Command: 
apiVersion: v1 
kind: PersistentVolumeClaim 
metadata: 
  name: model-storage-rwx 
spec: 
  accessModes: 
    - ReadWriteMany 
  resources: 
    requests: 
      storage: 1Ti             # Change the storage as required  
  storageClassName: model-storage-rwx 

Save the file and exit. (ctrl+s, ctrl+x) 

Using accessModes: ReadWriteMany (RWX) is critical when deploying multiple models or pods. It allows the same volume to be mounted by several pods simultaneously for concurrent access. Without RWX (e.g., if you use ReadWriteOnce), only a single pod would be able to mount the volume at a time - which breaks parallel deployments like serving 3–4 LLMs in different pods. 

 

## Apply the configuration: 

Command: kubectl apply -f pvc-llms.yaml 

## Check the status of the llm-storage pvc. It should be "Bound" and not "Pending".  

Command: kubectl get pvc 

## Mount PVC to the Pod 
Now create the Debug Pod and mount PVC to it. 

Command:  
kubectl run debug-pvc --image=ubuntu --overrides=' 
{ 
"apiVersion": "v1", 
"spec": { 
  "containers": [ 
    { 
      "name": "debug", 
      "image": "ubuntu", 
      "command": ["bash"], 
      "stdin": true, 
      "tty": true, 
      "volumeMounts": [ 
        { 
        "mountPath": "/mnt/model-storage-rwx", 
        "name": "llm-storage" 
        } 
      ] 
    } 
  ], 
  "volumes": [ 
    { 
    "name": "llm-storage", 
    "persistentVolumeClaim": { 
    "claimName": "model-storage-rwx" 
    } 
    } 
  ], 
  "restartPolicy": "Never" 
  } 
}' 
 

## Access the Debug Pod: 

Command: kubectl exec -it debug-pvc – bash 

 

## Create a Directory and install Dependencies: 
 
command: 
Create a directory where the model will be stored and install the necessary dependencies.  

mkdir -p /mnt/llm-storage/Qwen2.5-Coder-7B-Instruct 

## Install required packages 
apt update && apt install -y git git-lfs 
git lfs install 
 

# Clone Qwen2.5-Coder-32B-Instruct model 
cd /mnt/llm-storage/Qwen2.5-Coder-7B-Instruct 
git clone https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct . 
exit 

 

## Setting up KubeAI with Helm 
This guide explains how to install and set up KubeAI using KubeAI Helm chart. 
# Add the KubeAI Helm Repository 

Command: 
helm repo add kubeai https://www.kubeai.org 
helm repo update 


## install KubeAI 
Command: helm install kubeai kubeai/kubeai 


## Deploy KubeAI Models by creating llm-rwx.yaml file 

Command: helm install kubeai kubeai/kubeai 

# Add these lines to configure the GPUs and model Deployment. 
(Change the configurations based on GPU availability and Requirements) 

GNU nano 7.2 
qwen2.5-v1-7b-cpu: 
enabled: false 
features: [TextGeneration] 
url: 'ollama: //qwen2.5v1:7b' 
engine: OLlama 
minReplicas: 1 
resourceProfile: 'cpu: 1' 
qwen2.5-coder-7b-instruct: 
args : 
- -- max-model-len=8192 
- -- max-num-batched-token=16384 
- - - max-num-seqs=512 
- -- gpu-memory-utilization=0.98 
- -- tensor-parallel-size=2 
-- enable-prefix-caching 
- -- disable-log-requests 
- -- dtype=float16 
enabled: false 
engine: VLLM 
features : 
- TextGeneration 
resourceProfile: nvidia-gpu-1080ti : 2 
minReplicas: 1 
maxReplicas: 1 
scaleDownDelaySeconds: 30 
targetRequests: 200 
url: pvc: //model-storage-rwx/Qwen2.5-Coder-7B-Instruct 
 

Command:  Save the file and exit. (ctrl+s, ctrl+x) 

 

## Apply the configuration: 
Command: helm upgrade --install kubeai-models kubeai/models -f ./llm-rwx.yaml 

## Monitor the Deployment Process: 
Command: kubectl get pods --watch 

## Port-Forword to Access the Open web UI 
Coomand: kubectl port-forward svc/open-webui 8080:80 


## Naviagte to the Open web UI: 
Command: localhost:8000 

## Check the model is responding in open webui. 
Then forword the port of the specific model:  

Command: kubectl port-forward pod/model-qwen2.5-vl-7b-cpu-646b758c94-q99g6 8000:8000 

Check if it is up and running at localhost:8000 

 

## Then send a post request to specific post and validate the output. 
curl -v -X POST http://localhost:8000/v1/chat/completions \ 
 -H "Content-Type: application/json" \ 
 -d '{"model":"qwen2.5-vl-7b-cpu","messages":[{"role":"user","content":"Hello"}]}' 

 

## The this is the final url to send API request: http://localhost:8000/v1/chat/completions 


## References
- # Preparation 1: https://git.ki-cloud.sh/ralf.luebben/baukasten_kubeflow#software-installation
- # Preparation 2: https://git.ki-cloud.sh/kishan.ajudiya/baukasten-kubeai
 