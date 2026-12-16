# Запуск анализа на Windows

Файлы eda.py, contacts.py и run_eda.cmd должны лежать рядом с каталогами .venv и bootcamp_w1_2027. Внутри bootcamp_w1_2027/data нужны четыре файла Parquet из public_dataset.zip.

Из корня проекта в PowerShell

```powershell
.\run_eda.cmd
$LASTEXITCODE
Get-FileHash .\reports\*.json
```

Команда запускает оба расчёта последовательно, ограничивает Polars четырьмя потоками и записывает stdout и stderr в reports/eda.log и reports/contacts.log. При ошибке код возврата ненулевой. Запускать после завершения предыдущего расчёта, поскольку файлы результатов заменяются.

Контрольные суммы SHA-256 исходного архива и локальных результатов

- public_dataset.zip — 2CCE2D3672BE5735BD575E517706A41BD1C4A0E5DB941BDFBC18A5268765289C
- audit.json — CF3EFBF47EF7BB56AD5B1427D8AB30346B3240B66C4427DF69CF2C04746182E3
- contacts.json — 76BA293B14FBA5A5A1D6DB9AFFB377BF448A30BBFD351B2C1157DE4F73675F78
