import sys, os, subprocess, shutil
os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HUB_DOWNLOAD_TIMEOUT='180',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false')
print('Resources',shutil.disk_usage('.'),flush=True)
subprocess.check_call([sys.executable,'-m','pip','install','-q','transformers==5.23.0','huggingface_hub==1.33.0','safetensors'])
from huggingface_hub import snapshot_download, hf_hub_download
snapshot_download('Qwen/Qwen3.6-27B',revision='1cda14dd71a3f47115850eb790f416f165da1cb5',allow_patterns=['*.safetensors','*.json','*.jinja','*.txt'],max_workers=5)
print('Model ready',flush=True)
hf_hub_download('neuronpedia/jacobian-lens','qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt', revision='d2527c3cdbaa60dd4b65cbca1604921f044e989a')
print('Lens ready',flush=True)
