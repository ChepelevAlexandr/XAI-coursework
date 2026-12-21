"""Задачи регрессии с границей по медиане обучающей выборки."""
import io

_SPECS = {
    165: ('Concrete Compressive Strength', 'concrete+compressive+strength', 'C5PK67',
          'Concrete_Data.xls', 1030, 8, 'compressive strength'),
    242: ('Energy Efficiency', 'energy+efficiency', 'C51307', 'ENB2012_data.xlsx',
          768, 8, 'Y1 heating load'),
    291: ('Airfoil Self-Noise', 'airfoil+self+noise', 'C5VW2C',
          'airfoil_self_noise.dat', 1503, 5, 'scaled sound pressure'),
    294: ('Combined Cycle Power Plant', 'combined+cycle+power+plant', 'C5002N',
          'Folds5x2_pp.xlsx', 9568, 4, 'PE electric power output'),
}


def _sheet(uid, payload):
    """Use one sheet only. The power plant workbook contains shuffled copies."""
    if uid == 165:
        import xlrd
        with xlrd.open_workbook(file_contents=payload, logfile=io.StringIO()) as book:
            sheet = book.sheet_by_index(0)
            if sheet.ncols != 9 or 'cement' not in str(sheet.cell_value(0, 0)).lower():
                raise ValueError('concrete header')
            for i in range(1, sheet.nrows):
                yield sheet.row_values(i, 0, 8), sheet.cell_value(i, 8)
        return
    from openpyxl import load_workbook
    book = load_workbook(io.BytesIO(payload), read_only=True, data_only=True)
    try:
        # Keep Y1 exclusively as the response. Do not select Y2.
        first, last = {242: (1, 9), 294: (1, 5)}[uid]
        rows = book.worksheets[0].iter_rows(min_col=first, max_col=last, values_only=True)
        header = [str(x).strip().split()[0].upper() for x in next(rows)]
        expected = {242: 'X1 X2 X3 X4 X5 X6 X7 X8 Y1', 294: 'AT V AP RH PE'}[uid]
        if header != expected.split():
            raise ValueError(f'UCI {uid} header')
        for row in rows:
            if any(v is not None for v in row[:-1]):
                yield row[:-1], row[-1]
    finally:
        book.close()


def _records(uid, payload):
    if uid == 291:
        for line in payload.splitlines():
            if line.strip():
                fields = line.split()
                yield fields[:-1], fields[-1]
    else:
        yield from _sheet(uid, payload)
