# Creates qwen3.5-text:4b: qwen3.5:4b without its vision projector, which DocuMind
# never uses. Same weights file (no extra disk), ~370 MB less VRAM, so the LLM,
# embedder and reranker all fit on a 6 GB GPU. Run once, then set in .env:
#   OLLAMA_MODEL=qwen3.5-text:4b
param(
    [string]$Source = "qwen3.5:4b",
    [string]$Target = "qwen3.5-text:4b"
)
$ErrorActionPreference = "Stop"

$lines = ollama show --modelfile $Source
if ($LASTEXITCODE -ne 0) { throw "ollama show failed: run 'ollama pull $Source' first" }

# The first FROM is the language model; any later FROM is the vision projector.
$seenFrom = $false
$kept = foreach ($line in $lines) {
    if ($line -match '^FROM ') {
        if ($seenFrom) { continue }
        $seenFrom = $true
    }
    $line
}

$modelfile = Join-Path $env:TEMP "documind-text.Modelfile"
$kept | Set-Content -Path $modelfile -Encoding utf8
ollama create $Target -f $modelfile
Remove-Item $modelfile
ollama show $Target
