## Setup Instructions

### Install Ollama

**Windows**
```powershell
irm https://ollama.com/install.ps1 | iex
```

**Linux**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

to install the model, run:
```
ollama run llama3:8b
```

Ollama server needs to be running for the model to generate a response