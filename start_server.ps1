<#
  start_server.ps1 — запуск локальной модели (llama.cpp + Vulkan).

  Держи это окно открытым, пока работаешь с модулями курса.
  Остановить сервер: Ctrl+C или закрой окно.

  Флаги:
    -ngl (GpuLayers)  — сколько слоёв модели выгрузить на GPU. 99 = все.
                        Если не хватает VRAM — уменьши (например, 20).
    -c   (Context)    — размер контекста. Больше = больше видеопамяти.
    -Port             — порт. По умолчанию 8080 (его ждут модули курса).

  Примеры:
    .\start_server.ps1
    .\start_server.ps1 -GpuLayers 20 -Context 2048
#>
param(
    [string]$Model = "models\qwen2.5-3b-instruct-q4_k_m.gguf",
    [int]$GpuLayers = 99,
    [int]$Context = 4096,
    [int]$Port = 8080
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
Set-Location $Root

$server = Join-Path $Root "tools\llama.cpp\llama-server.exe"
$modelPath = Join-Path $Root $Model

if (-not (Test-Path $server)) {
    throw "llama-server не найден. Сначала выполни установку: .\install.ps1"
}
if (-not (Test-Path $modelPath)) {
    throw "Модель не найдена: $Model. Сначала выполни установку: .\install.ps1"
}

Write-Host "Запуск llama-server (GPU/Vulkan) на http://127.0.0.1:$Port" -ForegroundColor Green
Write-Host "Слоёв на GPU: $GpuLayers | Контекст: $Context | Остановить: Ctrl+C" -ForegroundColor DarkGray
Write-Host "Веб-чат модели откроется на http://127.0.0.1:$Port`n" -ForegroundColor DarkGray

& $server -m $modelPath -ngl $GpuLayers -c $Context --host 127.0.0.1 --port $Port
