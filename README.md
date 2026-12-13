# Лабораторная работа № 9

## Параллелизация неявной схемы для одномерного уравнения теплопроводности

[Отчёт с результатами, графиками и выводами](report.md)

| Параметр | Значение |
|---|---|
| Дисциплина | Параллельные вычисления |
| Студент | Юрьев Илья |
| Группа | ПИН-м-о-26-1 |
| Среда измерений | Windows 11 Pro · Python 3.12.4 · Intel MPI 2021.19.2 |

## Структура проекта

| Путь | Содержимое |
|---|---|
| [src/ros.py](src/ros.py) | Начальные и граничные условия, правая часть, диагонали, последовательная прогонка и решение |
| [src/parallel.py](src/parallel.py) | Декартова топология, обмен с соседями и блочная прогонка |
| [src/check.py](src/check.py) | Проверки по матрице производных, плотной системе и последовательной версии |
| [src/measure.py](src/measure.py) | Замеры для разных N, M и числа процессов |
| [src/refine.py](src/refine.py) | Проверка при уменьшении шага по времени |
| [src/profile.py](src/profile.py) | Отдельное измерение времени вызовов MPI |
| [src/analyze.py](src/analyze.py) | Построение графиков и расчёт показателей |
| [report](report) | Первичные данные, сохранённые решения, таблицы и рисунки |

## Подготовка

Команды выполняются в PowerShell из корня проекта. Для пути к окружению Intel MPI желательно использовать латиницу. Для обеих версий требуется Numba.

```powershell
$venv = "$env:LOCALAPPDATA\mpi-lab09"
py -3.12 -m venv $venv
& "$venv\Scripts\python.exe" -m pip install -r requirements.txt
$env:Path = "$venv\Scripts;$venv\Library\bin;$env:Path"
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '1'
$env:I_MPI_FABRICS = 'shm'
$env:I_MPI_PIN = '0'
$env:I_MPI_WAIT_MODE = '1'
```

## Проверка

```powershell
foreach ($p in 1,2,4,8,16) {
    mpiexec -n $p python -m mpi4py -m src.check
    if ($LASTEXITCODE) { throw "Ошибка проверки p=$p" }
}
```

В проверку включены сетка из лекции (200 отрезков, 300 шагов), неравные блоки и один внутренний узел на процесс. При первом запуске компилируются вычислительные функции.

## Эксперименты

Для пересчёта таблиц и построения графиков по сохранённым данным достаточно выполнить `python -m src.analyze`. Следующие команды запускают новую серию и заменяют исходные файлы в папке report.

```powershell
foreach ($p in 1,2,4,8,16) {
    mpiexec -n $p python -m mpi4py -m src.measure
    if ($LASTEXITCODE) { throw "Ошибка измерения p=$p" }
}
python -m src.refine
foreach ($p in 2,4,8,16) {
    mpiexec -n $p python -m mpi4py -m src.profile
    if ($LASTEXITCODE) { throw "Ошибка измерения обменов p=$p" }
}
python -m src.analyze
```

Первым запускается расчёт на одном процессе. Он сохраняет массивы для сверки с MPI. В [main.npy](report/main.npy) 21 строка и 20 001 столбец. Строка i соответствует моменту i / 10, столбец j — точке j / 20 000. Файлы остальных сеток названы по столбцу case в [metrics.csv](report/metrics.csv). Быстро посмотреть решение можно на [графике](report/solution.png).

Файлы p*.csv содержат отдельные замеры решения, profile*.csv — отдельные запуски с измерением вызовов MPI. Время дано в секундах. Текст отчёта относится к исходной серии.
