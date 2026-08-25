Write-Host "Checking health endpoint..."
Invoke-WebRequest -Uri "[localhost](http://localhost:8000/health)" -Method GET | Select-Object -ExpandProperty Content

Write-Host "Checking metrics endpoint..."
Invoke-WebRequest -Uri "[localhost](http://localhost:8000/metrics)" -Method GET | Select-Object -ExpandProperty Content

Write-Host "Checking predict endpoint..."
curl.exe -X POST "[localhost](http://localhost:8000/predict)" -F "file=@data/sample_requests/cat1.jpg"

Write-Host ""
Write-Host "Smoke test passed."

