import ctypes as ct
class Row(ct.Structure):
    _fields_=[(k,ct.c_double) for k in 'max_N l2_N J d defect du alpha'.split()]+[('bt',ct.c_int)]
class Log(ct.Structure):
    _fields_=[(k,ct.c_int) for k in 'status nit factors syncs'.split()]+[('rows',Row*96)]
