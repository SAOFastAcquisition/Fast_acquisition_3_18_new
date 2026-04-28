import gzip
import os, shutil
import glob as gb
from datetime import datetime
import winsound
from pathlib import Path


if __name__ == '__main__':
    start = datetime.now()

    date = '2026-03-18'
    spect = 'test'        # Вид наблюдений: 'sun', 'test', 'calibr', '_3c84'
    main_dir = date[0:4]
    data_dir = f'{date[0:4]}_{date[5:7]}_{date[8:]}{spect}'
    input_dir = f"G:/Fast_acquisition_3_18/{main_dir}/Primary_data_3_18/{data_dir}"

    az_dict = {'+24': '_01', '+20': '_02', '+16': '_03', '+12': '_04', '+08': '_05', '+04': '_06', '+00': '_07',
               '-04': '_08', '-08': '_09', '-12': '_10', '-16': '_11', '-20': '_12', '-24': '_13'}

    paths1 = gb.glob(str(Path(input_dir, "*.bin")))

    if paths1:
        for s in paths1:
            filename_in = s
            filename_out = f'{s}.gz'
            if not os.path.exists(filename_out):
                # обратите внимание как открывается выходной файл `gzip.open()`
                with open(filename_in, "rb") as fin, gzip.open(filename_out, "wb") as f_out:
                    # Читает файл по частям, экономя оперативную память
                    shutil.copyfileobj(fin, f_out)

                print(f"Несжатый размер: {str(s)} - {os.stat(filename_in).st_size}")
                print(f"Сжатый размер: {os.stat(filename_out).st_size}")

            if os.path.exists(s) & os.path.exists(f'{s}.gz'):
                os.remove(s)
                print(f"{s} удален.")
                winsound.Beep(1000, 500)  # Звуковой сигнал при 1000 Гц в течение 500 мс
                print(f'Process duration = {datetime.now() - start} hour:minute:sec')

    stop = datetime.now()
    print(f'Process duration = {stop - start} hour:minute:sec')
