import os
from multiprocessing import Process
import argparse

from src.util import divide_n
from src.read import ReadInnovusOutput, read_lef, read_lef_pin_map


def _positive_int(value):
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _parse_debug(value):
    normalized = value.lower()
    if normalized in ("true", "1", "yes", "on"):
        return True
    if normalized in ("false", "0", "no", "off"):
        return False
    raise argparse.ArgumentTypeError("expected a boolean value (true/false)")


class Paraser(object):
    def __init__(self) -> None:
        self.parser = argparse.ArgumentParser()
        self.parser.add_argument('--data_root', default='./data', help='the parent dir of innovus workspace')
        self.parser.add_argument('--lef_path', nargs='+', default=['./LEF/circuitnet.lef'], help='one or more paths to LEF files')
        self.parser.add_argument('--unit', type=_positive_int, default=2000, help='unit defined in the begining of DEF')
        self.parser.add_argument('--save_path', default='./out', help='save path')
        self.parser.add_argument('--process_capacity', type=_positive_int, default=10, help='positive number of worker groups')
        self.parser.add_argument('--debug', nargs='?', const=True, type=_parse_debug, default=False, help='disable multiprocessing (flag or explicit true/false)')

        # We give route def in place_def_name argument for simple. 
        # But users should provide place DEF here, due to the difference in place and route DEF from possible optDesign.
        self.parser.add_argument('--place_def_name', default='detailed_route.def.gz')
        self.parser.add_argument('--route_def_name', default='detailed_route.def.gz')
        self.parser.add_argument('--eGR_congestion_name', default='eGR_congestion') # congestion report from 'dumpNanoCongestArea'
        self.parser.add_argument('--route_congestion_name', default='route_congestion')
        self.parser.add_argument('--drc_rpt_name', default='drc.rpt')               # drc report from 'verify_drc'
        self.parser.add_argument('--twf_rpt_name', default='cts.twf')               # timing window file from 'write_timing_windows'
        self.parser.add_argument('--power_rpt_name', default='dyn_power.rpt')       # power report from 'report_power'
        self.parser.add_argument('--ir_rpt_name', default='route_dynamic_ir.rpt')   # ir report form 'report_power_rail_results'
        self.parser.add_argument('--n_time_window', default='20')                   # number of divided timing windows
        self.parser.add_argument('--scaling', default=None)

def read(read_list, arg, lef_dic, lef_dic_jnet):

    for path in read_list:
        path = os.path.join(arg.data_root, path)
        save_name = os.path.basename(path)
        process_log = ReadInnovusOutput(path, arg, save_name, lef_dic)

        ### call functions to get features, reference in README ###

        process_log.read_route_def()        
        process_log.read_place_def()
        process_log.compute_cell_density()
        process_log.get_RUDY()

if __name__ == '__main__':
    argp = Paraser()
    arg = argp.parser.parse_args()
    if not os.path.exists(arg.save_path):
        os.makedirs(arg.save_path)
    lef_dic = {}
    lef_dic_jnet = {}
    for i in arg.lef_path:
        lef_dic = read_lef(i, lef_dic, arg.unit)
        lef_dic_jnet = read_lef_pin_map(i, lef_dic_jnet, arg.unit)

    read_list = os.listdir(arg.data_root)
    nlist = divide_n(read_list, arg.process_capacity) 

    if arg.debug:
        read(read_list, arg, lef_dic, lef_dic_jnet)
    else:
        process = []
        for divided_list in nlist:
            p = Process(target=read, args=(divided_list, arg, lef_dic, lef_dic_jnet))
            process.append(p)
        for p in process:
            p.start()
        for p in process:
            p.join()