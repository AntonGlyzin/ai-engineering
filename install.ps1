<#
  install.ps1 — установка окружения курса «Локальные LLM на своём ПК».

  Что делает (идемпотентно — можно запускать повторно):
    1. Создаёт виртуальное окружение Python (env).
    2. Ставит Python-зависимости из requirements.txt.
    3. Скачивает движок llama.cpp (сборка Vulkan для Windows x64).
    4. Скачивает модель Qwen2.5-3B-Instruct (GGUF, квант Q4_K_M, ~2 ГБ).

  Примеры запуска:
     .\install.ps1
     .\install.ps1 -SkipModel                                  # без модели
     # лёгкая модель для профиля qwen15b из модуля 1 (нужен ещё -ModelRepo):
     .\install.ps1 -ModelRepo Qwen/Qwen2.5-1.5B-Instruct-GGUF `
                   -ModelFile qwen2.5-1.5b-instruct-q4_k_m.gguf
#>
param(
    [string]$ModelRepo = "Qwen/Qwen2.5-3B-Instruct-GGUF",
    [string]$ModelFile = "qwen2.5-3b-instruct-q4_k_m.gguf",
    [switch]$SkipModel,
    [switch]$SkipEngine
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
Set-Location $Root

Write-Host "=== Репозиторий: $Root ===" -ForegroundColor Cyan

# --- 1. Проверка Python ---
try {
    python --version | Out-Null
} catch {
    throw "Python не найден. Установи Python 3.10+ и добавь его в PATH."
}

# --- 2. Виртуальное окружение ---
Write-Host "`n[1/4] Виртуальное окружение..." -ForegroundColor Yellow
if (-not (Test-Path "env\Scripts\python.exe")) {
    python -m venv env
}
$py = Join-Path $Root "env\Scripts\python.exe"

# --- 3. Python-зависимости ---
Write-Host "`n[2/4] Python-зависимости (requirements.txt)..." -ForegroundColor Yellow
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt

# --- 4. Движок llama.cpp (Vulkan) ---
if (-not $SkipEngine) {
    Write-Host "`n[3/4] Движок llama.cpp (Vulkan, Windows x64)..." -ForegroundColor Yellow
    $toolsDir = Join-Path $Root "tools\llama.cpp"
    if (Test-Path (Join-Path $toolsDir "llama-server.exe")) {
        Write-Host "llama-server уже установлен — пропускаю."
    } else {
        New-Item -ItemType Directory -Force -Path $toolsDir | Out-Null
        Write-Host "Ищу последнюю сборку *bin-win-vulkan-x64.zip..."
        $releases = Invoke-RestMethod "https://api.github.com/repos/ggml-org/llama.cpp/releases"
        $asset = $releases | ForEach-Object { $_.assets } |
                 Where-Object { $_.name -like "*bin-win-vulkan-x64.zip" } |
                 Select-Object -First 1
        if (-not $asset) { throw "Не нашёл сборку *bin-win-vulkan-x64.zip в релизах llama.cpp." }

        $zip = Join-Path $env:TEMP $asset.name
        Write-Host "Скачиваю $($asset.name)..."
        Invoke-WebRequest $asset.browser_download_url -OutFile $zip

        # Распаковываем во временную папку и переносим файлы движка в tools\llama.cpp.
        $tmp = Join-Path $env:TEMP ("llama_" + [guid]::NewGuid().ToString("N"))
        Expand-Archive -Path $zip -DestinationPath $tmp -Force
        $exe = Get-ChildItem -Recurse -Filter "llama-server.exe" $tmp | Select-Object -First 1
        if (-not $exe) { throw "В архиве нет llama-server.exe." }
        Copy-Item (Join-Path $exe.DirectoryName "*") $toolsDir -Recurse -Force
        Remove-Item $tmp -Recurse -Force
        Remove-Item $zip -Force
        Write-Host "llama-server установлен в tools\llama.cpp"
    }
} else {
    Write-Host "`n[3/4] Движок — пропущено (-SkipEngine)." -ForegroundColor DarkGray
}

# --- 5. Модель ---
if (-not $SkipModel) {
    Write-Host "`n[4/4] Модель $ModelFile..." -ForegroundColor Yellow
    $modelPath = Join-Path $Root "models\$ModelFile"
    if (Test-Path $modelPath) {
        Write-Host "Модель уже скачана — пропускаю."
    } else {
        New-Item -ItemType Directory -Force -Path (Join-Path $Root "models") | Out-Null
        $url = "https://huggingface.co/$ModelRepo/resolve/main/$ModelFile"
        Write-Host "Скачиваю ~2 ГБ (может занять несколько минут)..."
        curl.exe -L --fail -o $modelPath $url
        Write-Host "Модель сохранена: models\$ModelFile"
    }
} else {
    Write-Host "`n[4/4] Модель — пропущено (-SkipModel)." -ForegroundColor DarkGray
}

Write-Host "`nГотово! Запусти локальную модель:  .\start_server.ps1" -ForegroundColor Green
