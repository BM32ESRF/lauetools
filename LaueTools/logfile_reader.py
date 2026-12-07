# SPEC and BLISS reader
# initially 2016-11-23
# Sam Tardif (samuel.tardif@gmail.com)
# Python3 compatibility by Nils Blanc
# Modified to store scan lines by L. Renversade (2018)
# added functions to read hdf5 file by J.S. Micha (2022)

""" this file in intended to be name logfilereader.py and be located in main lauetools folder"""

import copy, os, re, time
import numpy as np
import datetime

minute=float

class _LazyModule:
    """module imported at its first use (faster start of the LaueTools GUIs)"""

    def __init__(self, name):
        self._name, self._module = name, None

    def __getattr__(self, attr):
        if self._module is None:
            import importlib
            self._module = importlib.import_module(self._name)
        return getattr(self._module, attr)


pd = _LazyModule('pandas')   # pandas (0.9 s) imported at its first use

try:
    import matplotlib.pyplot as plt
    from matplotlib.widgets import MultiCursor
except:
    pass
try:
    import h5py
    #TODO better use silx.io to avoid the locking issue and the h5py dependency
except ModuleNotFoundError:
    print('warning: h5py is missing. It is useful for playing with hdf5 for some LaueTools modules. Install it with pip> pip install h5py')

import LaueTools.IOLaueTools as IOLT
import LaueTools.generaltools as GT
import LaueTools.IOimagefile as IOimage

# DEFAULT_SCALAR_COUNTERS = ['mon','epoch','integration_time','fluo','fluoCu']
# DEFAULT_POSITIONERS = ['xech', 'yech', 'zech', 'sx', 'sy', 'sz','hfoc', 'pfoc', 'zf', 'yf','xtech', 'ytech', 'thf', 'xps', 'yps', 'Edia', 'eigerth1']

FORBIDDENCOUNTERS = ['eiger4m',]  # 2D counters and heavy to read without purpose

class H5file:
    """BLISS hdf5 file of an experiment: table of its scans (pandas), selection and filtering of the scans"""
    defaultcolumns = ['start_time', 'end_time',
                      'sample_dataset_scanindex', 'fullcommand',
                                              'scanindex','scantype','motors','localhdf5file','imagefolder', 'endreason','samplename']
    defaultCCDLabel = 'sCMOS'

    def __init__(self, h5filefullpath, CCDLabel=None, name='logfile'):
        self.path = h5filefullpath
        self.listscans = None
        self.listcts = None
        self.dfallscans = None # dataframe allscans
        self.selectedscans = {} # dict of scans  key is integer (datraframe index)
        self.selectedscansindices = []  # list of selected scans indices
        self.CCDLabel = CCDLabel
        self.name = name # just an optional name of the object

    def setCCDLabel(self, CCDLabel):
        """detector of the images of the scans (default sCMOS)"""
        self.CCDLabel = CCDLabel if CCDLabel is not None else H5file.defaultCCDLabel
    
    def getscans(self, n_last:int=100000,
                        node_prefix:str=None, 
                        node_substrings: list = None,
                        substrings_logic: str = "OR",
                        only_endreason_SUCCESS:bool=False,
                        exclude_substrings: list = None,
                        verbose:int=0, node_filter=None):
        """node_filter: optional function(node name) -> bool, nodes (scans) kept if True (applied with the
        other conditions while reading the file)"""
        self.listscans, self.listcts = get_scans_cts(self.path,
                                    n_last=n_last, node_prefix=node_prefix,
                                    node_substrings=node_substrings,
                                    substrings_logic=substrings_logic,only_endreason_SUCCESS=only_endreason_SUCCESS, exclude_substrings=exclude_substrings,
                                    verbose=verbose-1, node_filter=node_filter)
        self.listscans = [[str(_k)]+elem for _k, elem in enumerate(self.listscans)]
        self.listcts = [[str(_k)]+elem for _k, elem in enumerate(self.listcts)]
        if verbose>0:
            print("number scans found :",len(self.listscans))
            print("number saved count commands found: ",len(self.listcts))
        self._build_dfallscans()

    def _build_dfallscans(self):
        pd.set_option('display.max_rows', None)
        dfallscans = pd.DataFrame(self.listscans, columns=['logfile_scanindex']+H5file.defaultcolumns)


        # Convert start_time and end_time to datetime
        dfallscans['start_time'] = pd.to_datetime(dfallscans['start_time'])
        dfallscans['end_time'] = pd.to_datetime(dfallscans['end_time'])
        
        # Compute duration in hours (rounded to 2 decimals)
        duration_hours = ((dfallscans['end_time'] - dfallscans['start_time']).dt.total_seconds() / 3600).round(2)
        
        # Insert the duration column at the 3rd position (index 2)
        dfallscans.insert(2, 'duration_hours', duration_hours)

        self.dfallscans = dfallscans
            
    def __getitem__(self, index):
        return self.dfallscans.iloc[index]
    
    def getall(self, property):
        """
        Return a numpy array with the values of a given property for all scans

        Parameters
        ----------
        property : str
            Column name of the property to retrieve

        Returns
        -------
        array : numpy array
            Array with the values of the property

        Raises
        ------
        KeyError
            If the property is not found in the dataframe of scans
        """
        if self.dfallscans is None:
            self._build_dfallscans()
        if property not in self.dfallscans.columns:
            raise KeyError("Unknown column property '%s' for H5file" % str(property))
        return self.dfallscans[property].to_numpy()
    
    def build_dict_scan(self, item_idx:int, verbose=True)->dict:
        """
        Build a scan object from the pandas dataframe of all scans and given index
        
        Parameters
        ----------
        item_idx : int
            Index of the scan to build
        verbose : bool
            Print a message when the scan is built
        
        Returns
        -------
        Scan
            The built Scan object
        """
        if self.CCDLabel is None:
            self.CCDLabel = H5file.defaultCCDLabel

        if item_idx >= len(self.dfallscans):
            GT.printyellow(f'this index {item_idx} is not an entry (row) in logfile.dfallscans pandas dataframe')
            return {}

        scans_dict = build_dict_scan(item_idx, self.dfallscans, self.CCDLabel)

        self.selectedscans[item_idx]= scans_dict
        self.selectedscansindices.append(item_idx)

        if verbose:
            print(f"scan %d built and stored in {self.name}.selectedscans"%item_idx)
        return scans_dict

    def getselectedscansindices(self):
        """sorted indices of the selected scans"""
        return sorted(self.selectedscansindices)


    def selectscansGUI(self, nmax:int=None, additionalcolumns:list=['imagefolder'], verbose:int=0):

        """
        Interactive GUI to select scans from the h5file

        Parameters
        ----------
        nmax : int, optional
            Maximum number of scans to display. The default is None.
        additionalcolumns : list, optional
            Additional columns to display from the dataframe df. The default is ['imagefolder'].
        verbose : int, optional
            Print message when a scan is selected. The default is 0.

        Returns
        -------
        None.

        """
        from ipywidgets import widgets, interact, interactive, fixed, interact_manual
        df =  self.dfallscans[:nmax]
        
        # List of labels (column headers)
        #column_labels = df.columns.tolist()

        column_labels = ['logfile_scanindex','sample_dataset_scanindex','fullcommand','motors']
        if additionalcolumns is not None: column_labels += additionalcolumns

        # Create an Output widget
        output = widgets.Output()

        # Create header dynamically
        header = widgets.HBox([widgets.HTML(value="<b>_____________</b>")]+[
            widgets.HTML(value=f"|________<b>{label}_______</b>") for label in column_labels
        ])  

        # Function to handle button click
        def make_click_handler(index):
            def on_click(b):
                print(f"Button clicked for index {index}, self: {self}")  # Debug
                row = df.iloc[index]
                with output:
                    output.clear_output()
                    self.build_dict_scan(index)
                    GT.printgreen(f"Added scan {index} to self.selectedscans")
            return on_click

        # Generate rows
        rows = []

        for i, row in df.iterrows():
            cell_widgets = [widgets.Label(value=str(row[label])+'  |  ') for label in column_labels]
            action_button = widgets.Button(description="Select", layout=widgets.Layout(width="80px"))
            action_button.on_click(make_click_handler(i))
            
            row_widget = widgets.HBox([action_button]+cell_widgets)
            rows.append(row_widget)

        rows.append(output)
        # Display table
        display(widgets.VBox([header] + rows))


    def filterby(self, columnname, value, verbose:int=1, nmax=None, openGUI=True, resetscanslist=False):
        """scans whose column columnname equals value (resetscanslist: keep only them in the table)"""
        self._build_dfallscans()
        filterdfscans = self.dfallscans[self.dfallscans[columnname]==value]
        if resetscanslist:
            self.dfallscans = filterdfscans
        if verbose>0:
            print("number scans found after filtering: ",len(filterdfscans))
        if openGUI:
            self.selectscansGUI(nmax=nmax, verbose=verbose-1)
        return filterdfscans
    
    def findstrings(self, string_dataset=None, string_fullcommand=None, columnnames=['sample_dataset_scanindex','fullcommand'], verbose:int=1, nmax=None, openGUI=False, resetscanslist=False):
        """
        Filter scans in the pandas dataframe by searching for strings in two columns.

        Parameters
        ----------
        string_dataset : str, optional
            String to search for in the 'sample_dataset_scanindex' default column. (or the first column of columnnames)
            If None, no filtering is done on this column (default is None).
        string_fullcommand : str, optional
            String to search for in the 'fullcommand' default column. (or the second column of columnnames)
            If None, no filtering is done on this column (default is None).
        columnnames : list, optional
            List of column names in which to search for strings.
            The default is ['sample_dataset_scanindex','fullcommand'].
        verbose : intbool, optional
            If True, prints additional information for debugging purposes (default is 1).
        nmax : int, optional
            Maximum number of scans to display in the GUI. The default is None.
        openGUI : bool, optional
            If True, opens a GUI to select scans from the filtered dataframe (default is True).

        Returns
        -------
        DataFrame
            The filtered dataframe of scans.
        """
        self._build_dfallscans()

        if string_dataset is None: string_dataset = ''
        if string_fullcommand is None: string_fullcommand = ''
        conddataset=self.dfallscans[columnnames[0]].str.contains(string_dataset, case=False, regex=False)
        condfullcommand =self.dfallscans[columnnames[1]].str.contains(string_fullcommand, case=False, regex=False)
        
        cond = conddataset & condfullcommand
        filterdfscans= self.dfallscans[cond]
        if resetscanslist:
            self.dfallscans = filterdfscans
            GT.printyellow("resetting self.dfallscans")
        if verbose>0:
            print("number scans found after filtering: ",len(filterdfscans))
        if openGUI:
            self.selectscansGUI(nmax=nmax)
        return filterdfscans

    def getscanfromimage(self, imagefullpath:str, verbose:int=1, CCDLabel:str='sCMOS', timespan_minutes:minute=300):
        """
        Retrieve scan information from an image file.

        This function uses the image file's metadata to extract the associated
        scan command, image date, and scan index from the log file.

        Parameters:
        -----------
        imagefullpath : str
            The full path to the image file from which scan information is to be extracted.
        verbose : bool, optional
            If True, prints additional information for debugging purposes (default is True).
        timespan_minutes : int, timespan in minutes to look for the beginning of the scan to which belong the image for EIGER detector

        Returns:
        --------
        blisscommand : str
            The associated BLISS command for the scan.
        imagedate : str
            The date when the image was captured.
        logfile_scanindex : int
            The scan index as found in the log file.
        """
        blisscommand = None
        imagedate = None
        logfile_scanindex = None
        if CCDLabel == 'sCMOS':
            blisscommand, imagedate, logfile_scanindex, dfallscansgooddate=IOimage.fromscmosdate2blisscommand(imagefullpath, self.dfallscans, returndataframe=True)

        elif CCDLabel == 'EIGER_4MCdTe':  # assuming EIGER detector single frame (not stacked images)
            with h5py.File(imagefullpath,'r',locking=False) as f:
                detectormodel = f['/entry_0000/CRGIF/eiger4m/detector_information/model'][()]
                start_time = f['/entry_0000/start_time'][()]
                # Decode the byte string to a regular string and parse it
                date_str = start_time.decode('utf-8')
                dt = datetime.datetime.strptime(date_str, '%Y-%m-%dT%H:%M:%SZ')
                # Extract the components as a tuple
                querydatetuple = (dt.year, dt.month, dt.day, dt.hour+2, dt.minute, dt.second)
                if verbose>0:
                    print('detectormodel',detectormodel)
                    print('start_time',start_time)
                dfallscansgooddate = self.getscansfromdate(querydatetuple,timespan=timespan_minutes, verbose=verbose)

                if len(dfallscansgooddate)==0:
                    print("no scan found for this image")
                elif len(dfallscansgooddate)>1:
                    print("multiple scans found for this image, using first one")
                    blisscommand = dfallscansgooddate.fullcommand.values[0]
                    imagedate = datetime.datetime(*querydatetuple)
                    logfile_scanindex = int(dfallscansgooddate.logfile_scanindex.values[0])
                else:
                    blisscommand = dfallscansgooddate.fullcommand.values
                    imagedate = datetime.datetime(*querydatetuple)
                    logfile_scanindex = int(dfallscansgooddate.logfile_scanindex.values)
            
        if verbose>0:
            print("blisscommand: ",blisscommand)
            print("imagedate: ",imagedate)
            print("logfile_scanindex: ",logfile_scanindex)

        return blisscommand, imagedate, logfile_scanindex, dfallscansgooddate

    def getscansfromdate(self, datetuple, timespan:minute=None, verbose=True):
        """
        Retrieve scans occurring within a specified time frame around a given date.

        This function filters scans from the dataframe `dfallscans` based on a query
        date and an optional time span. If no time span is provided, it returns scans
        that are active at the exact query date. If a time span is provided, it returns
        scans that start and end within the specified minutes around the query date.

        Parameters:
        -----------
        datetuple : tuple
            A tuple representing the date and time for querying in the format 
            (year, month, day, hour, minute, second).
        timespan : int, float, optional
            The time span in minutes around the query date to filter scans. If None,
            only scans active at the query date are returned (default is None).
        verbose : int, optional
            If True, prints additional information for debugging purposes (default is 1).

        Returns:
        --------
        DataFrame
            A pandas DataFrame containing the scans that match the specified time frame.
        """

        querydate = datetime.datetime(*datetuple) # datetuple = (2025,7,24,23,33,30)  # y m d  h min sec
        if verbose>0:
            print('querydate',querydate)

        df = self.dfallscans
        if timespan is None:
            mask = (df['end_time'] > querydate.isoformat()) & (df['start_time'] <= querydate.isoformat())
        elif isinstance(timespan, (int, float)):  # in minutes
            minidate = datetime.datetime.fromtimestamp(querydate.timestamp()-timespan*60)
            maxidate = datetime.datetime.fromtimestamp(querydate.timestamp()+timespan*60)
            mask = (df['end_time'] < maxidate.isoformat()) & (df['start_time'] > minidate.isoformat() )
                    
        dfallscansgoodperiod = df.loc[mask]

        if verbose>0:
            print('fullcommand',dfallscansgoodperiod.fullcommand.values)
            print('imagefolder',dfallscansgoodperiod.imagefolder.values)
            print('localhdf5file',dfallscansgoodperiod.localhdf5file.values)
        return dfallscansgoodperiod

class SpecFile:
    """
    Simple class to read SPEC file or BLISS hdf5 file. The main purposes are :
    (i) read the header and initiate the relevant properties
    (ii) build a dictionary of the scan number and their binary position in the file
    The latter allows for faster subsequent scan reading
    :param filetype: str, 'spec' or 'hdf5'
    :param collectallscans: bool, True, collect all scans
    :param onlywirescan: bool, True, collect only wire scan, ie ascan of zf or yf motor
    :param onlymesh: bool, True, collect only amesh scan or fscan2d(ie 2D scan)
    
    Definition:
    -----------
    SpecFile(spec_file, verbose = False)
     > spec_file : string
     > scan_numbers : integer or as tuple/list/array of integer
    Attributes (typical):
    -----------
    comments........all comments
    date............scan start datestamp
    file............string of the SPEC file name
    scan_dict.......dictionary {scan number : binary position in file}
    Examples:
    --------
    # read the specfile
    In : sf = SpecFile('./lineup0.dat')

    author: S. Tardif
    """

    # dictionary definitions for handling the spec identifiers
    def __param__(self):
        return {'S': self.__scanline__,
                'D': self.__dating__,
                'T': self.__counting__,
                'G': self.__configurating__,
                'Q': self.__hkl__,
                'O': self.__motorslabeling__,
                'o': self.__motorslabelingnospace__,
                'P': self.__positioning__,
                'M': self.__marccdpath__,
                'N': self.__speccol__,
                'L': self.__counterslabeling__,
                'C': self.__commenting__,
                '@': self.__special__,
                'XIAFILE': self.__xiafilenaming__,
                'XIACALIB': self.__xiacalibrating__,
                'XIAROI': self.__xiaroidefining__}

    def __scanline__(self, l):
        self.number = int(l.split()[1])
        self.type = l.split()[2]
        self.args = l.split()[3:]
        self.command = l[3 + len(l.split()[1]) + 2:].rstrip()

    def __dating__(self, l):
        self.date = l[3:]

    def __counting__(self, l):
        self.ct = float(l.split()[1])
        self.ct_units = l.split()[2]

    def __configurating__(self, l):
        self.__config__ = self.__config__ + l[3:] + " "

    def __hkl__(self, l):
        self.Qo = l[3:].split()

    def __motorslabeling__(self, l):
        self.__motorslabels__ = self.__motorslabels__ + l[3:] + " "

    def __motorslabelingnospace__(self, l):
        self.__motorslabelsnospace__ = self.__motorslabelsnospace__ + l[3:] + " "

    def __positioning__(self, l):
        self.__positions__ = self.__positions__ + l[3:] + " "

    def __speccol__(self, l):
        self.N = int(l[3:])

    def __counterslabeling__(self, l):
        self.counters = l.split()[1:]

    def __commenting__(self, l):
        self.comments = self.comments + l[3:]

    def __marccdpath__(self, l):
        self.M = l.split()[1:]

    def __special__(self, l):
        self.__param__()[l[2:].split(' ')[0]](l)

    def __xiafilenaming__(self, l):
        self.xianame = l.split()[1:][0]
        if not hasattr(self, "xiaroi"):
            self.xiaroi = dict()

    def __xiacalibrating__(self, l):
        self.xiacalib = l.split()[1:][0]

    def __xiaroidefining__(self, l):
        if not hasattr(self, "xiaroi"):
            self.xiaroi = dict()
        self.xiaroi[l.split()[1]] = [int(l.split()[2]), int(l.split()[3]), int(l.split()[4]), int(l.split()[5]),
                                     int(l.split()[6])]

    def __init__(self, spec_file, verbose=False, filetype='spec', collectallscans=True,
                                                                onlywirescan=False,onlymesh=False):
        # init a bunch of stuff that will also be used by the children class Scan
        self.file = spec_file

        self.collectallscans = collectallscans
        self.onlywirescan = onlywirescan
        self.onlymesh = onlymesh

        self.filetype = filetype # 'spec'  # 'hdf5'

        self.__motorslabels__ = ""  # list of all motors in the experiment
        self.__motorslabelsnospace__ = ""  # list of all motors in the experiment
        self.__positions__ = ""  # list the values of all motors
        self.__config__ = ""  # list the values of the UB matrix config
        self.comments = ""
        # next attributes come with the reading of the file
        self.scan_dict = {}  # dictionary to store the position in the file of the scans
        self.cmd_list =  {}  # list to store scan line strings

        if filetype == 'spec':
            try:
                with open(spec_file,
                        'r') as f:  # the U mode indicates universal line break, essential for accurate counting. # python3.12 anymore rU
                    # first read the file header (mostly comments and motors definition)
                    # up to the first scan (identified by a line starting with "#S"
                    reading_header = True
                    while reading_header:
                        position_in_file = f.tell()  # get the position AHEAD of the scan first line
                        l = f.readline()
                        if len(l) > 1:  # not an empty line
                            if l[:2] == '#S':
                                reading_header = False
                                scan_number = int(l.split()[1])
                                if verbose:
                                    print("after reading the header, found scan {} at location {}".format(scan_number,
                                                                                                        position_in_file))
                                self.scan_dict[scan_number] = position_in_file
                                self.cmd_list[scan_number] = l[3:-1]
                            else:
                                try:
                                    self.__param__()[l[1]](l)
                                except KeyError:
                                    if verbose: print("unprocessed line:" + l)
                    reading_file = True  # change this switch when the end of file is reached (i.e. read an empty string)
                    while reading_file:
                        position_in_file = f.tell()  # get the position AHEAD of the scan first line
                        l = f.readline()
                        if len(l) > 1:  # not an empty line
                            if l[:2] == '#S':
                                scan_number = int(l.split()[1])
                                if verbose:
                                    print("found scan {} at location {}".format(scan_number, position_in_file))
                                self.scan_dict[scan_number] = position_in_file
                                self.cmd_list[scan_number] = l[3:-1]
                        if l == "":
                            reading_file = False
            except IOError:
                print("could not find the file {}".format(spec_file))
        elif filetype == 'hdf5':
            selp, allp = getscans_from_hdf5file(spec_file, collectallscans=self.collectallscans,
                                                            onlywirescan=self.onlywirescan, onlymesh=self.onlymesh,
                                                            verbose=verbose)
            self.scan_dict = self.get_scandict(selp)
            self.cmd_list = self.get_cmd_list(selp)
            #self.filetype ='hdf5'


    def get_cmd_list(self, listprops):
        """ return dict of commands in the list (generated by getwirescan_from_hdf5file)"""
        return { elem[0]: elem[5] for elem in listprops}

    def get_scandict(self, listprops):
        """ return dict of keys ... (only to fit the previous spec-related interface)
        (generated by getwirescan_from_hdf5file)"""
        return { elem[0]: elem[0] for elem in listprops}

    def get_file(self, listprops):
        """ return master file corresponding to listprops (generated by getwirescan_from_hdf5file)"""
        return listprops[0][-1]

    def get_date(self, listprops):
        """ return date of file corresponding to listprops (generated by getwirescan_from_hdf5file)"""
        return listprops[0][3]

# helper function of listprops generated by getwirescan_from_hdf5file
def get_cmd_list(listprops):
    """ return dict of commands in the list (generated by getwirescan_from_hdf5file)"""
    return { elem[0]: elem[4] for elem in listprops}
def get_scandict(listprops):
    """ return dict of keys ... (only to fit the previous spec-related interface)
    (generated by getwirescan_from_hdf5file)"""
    return { elem[0]: elem[0] for elem in listprops}
def get_file(listprops):
    """ return master file corresponding to listprops (generated by getwirescan_from_hdf5file)"""
    return listprops[0][-1]

def get_date(listprops):
    """ return date of file corresponding to listprops (generated by getwirescan_from_hdf5file)"""
    return listprops[0][3]
class Scan(SpecFile):
    """
    Simple class to read extract scans from SPEC files. All the parameters of the scan and the data are read
    and stored as attributes.

    Definition:
    -----------
    Scan(spec_file, scan_numbers, verbose = False)
     > spec_file as SpecFile object or string (in this case a SpecFile object will be instanced)
     > scan_numbers as integer or as tuple/list/array of integer

    Attributes:
    -----------
    <countername>...data in counter <countername> (see counters for description)
    number..........scan number of the first scan in the list
    scan_numbers....list of all the scans included
    type............scan type
    args............scan arguments (motor start stop npoints counting)
    date............scan start datestamp
    ct..............scan counting time per point
    Qo..............H K L position at start of scan
    M...............MarCCD image file path
    N...............number of counters
    counters........list of counters
    motors..........dictionary of motors and their initial position
    comments........all comments
    tstart, tend....starting and finishing time
    duration........duration in s
    time_per_point..duration per point
    Examples:
    --------
    # read the specfile
    In : sf = SpecFile('./lineup0.dat')
    # read the scan
    In : scan = Scan(sf, 265)

    # read a series of scans
    In : scan = Scan(sf, (265,266,270))
    In : scan = Scan(sf, arange(265,270))

    # learn about the motors
    In : scan.motors
    Out:
    {'Chi': -144.8913,
     'Phi': 176.9778,
     ...
     'xpr3z': -8.8}

    # extract the info on a particular motor
    In : scan.motors['tth']
    Out: 35.042

    # plot two counters vs each others
    In : plot(scan.th,scan.det/scan.IC1)

    author: L. Renversade
    """

    def __init__(self, spec_file, scan_numbers, verbose=False, filetype='spec'):
        if type(spec_file) == str:
            spec_file = SpecFile(spec_file)
        self.file = spec_file.file
        try:
            len_scan_number = len(scan_numbers)  # it is a list of scan
        except TypeError:
            scan_numbers = [scan_numbers, ]  # it is a simple scan, we make a len 0 list
        scan_number = scan_numbers[0]  # for all intents and purposes
        # recover the names of the motors from the header of the SPEC file (i.e. the SpecFile instance)
        self.__motorslabels__ = spec_file.__motorslabels__  # list of all motors in the experiment
        self.__motorslabelsnospace__ = spec_file.__motorslabelsnospace__  # list of all motors in the experiment
        # prepare the scan-specific attributes
        self.__positions__ = ""  # list the values of all motors
        self.__config__ = ""  # list the values of the UB matrix config
        self.scan_numbers = scan_numbers
        self.comments = ""

        with open(self.file, 'r') as f:  # python3.12 anymore rU
            # read the first (and possibly only) scan in the list
            # now try to find the scan
            f.seek(spec_file.scan_dict[scan_number])
            l = f.readline()
            if verbose: print("reading scan " + l)

            # read the scan header
            while l[0] == '#':
                try:
                    self.__param__()[l[1]](l)
                except KeyError:
                    if verbose: print("unprocessed line:\n" + l)
                l = f.readline()

            # finally read the data (comments at the end are also read and added to the comment attribute)
            data = [list(map(float, l.split()))]
            l = f.readline()
            while l != '\n' and l != '':
                if l[0] == '#' and l[1] != 'C':
                    break
                if l[0] == '#':
                    try:
                        self.__param__()[l[1]](l)
                    except KeyError:
                        if verbose: print("unprocessed line:\n" + l)
                else:
                    data.append(list(map(float, l.split())))
                l = f.readline()

            # now get the data for each scan in the list
            if len(scan_numbers) > 0:
                for scan_number in scan_numbers[1:]:
                    # now try to find the scan
                    f.seek(spec_file.scan_dict[scan_number])
                    l = f.readline()
                    if verbose: print("reading scan " + l)

                    # check that we actually concatenate similar scans !
                    similar_scan = (l.split()[2] == self.type)
                    if len(self.args) > 1:
                        try:
                            similar_scan = similar_scan * (l.split()[3] == self.args[0])
                        except ValueError:
                            similar_scan = False
                    if len(self.args) > 5:
                        try:
                            similar_scan = similar_scan * (l.split()[6] == self.args[3])
                        except ValueError:
                            similar_scan = False

                    if similar_scan:
                        # read pass the scan header
                        while l[0] == '#':
                            l = f.readline()

                        # finally read the data (comments at the end are also read and added to the comment attribute)
                        data.append(list(map(float, l.split())))
                        l = f.readline()
                        while l != '\n' and l != '':
                            if l[0] == '#' and l[1] != 'C':
                                break
                            if l[0] == '#':
                                try:
                                    self.__param__()[l[1]](l)
                                except KeyError:
                                    if verbose: print("unprocessed line:\n" + l)
                            else:
                                data.append(list(map(float, l.split())))
                            l = f.readline()
                    else:
                        print("not all scans are the same type")

            # set the data as attributes with the counter name
            for i in range(len(self.counters)):
                # print(i,range(len(self.counters)),self, self.counters[i], np.asarray(data).shape, np.asarray(data), data)
                setattr(self, self.counters[i], np.asarray(data)[:, i])

            # make the motors/positions dictionary
            # usual case
            if len(self.__motorslabels__.split()) == len(self.__positions__.split()):
                self.motors = dict(zip(self.__motorslabels__.split(), list(map(float, self.__positions__.split()))))
            # when some motors names have spaces and there is a second line (small o) to describe them
            elif len(self.__motorslabelsnospace__.split()) == len(self.__positions__.split()):
                self.motors = dict(
                    zip(self.__motorslabelsnospace__.split(), list(map(float, self.__positions__.split()))))

            # TEST : attribute-like dictionary
            # removed due to conflicts when a motor was also a counter
            #		for motor in self.motors:
            #								setattr(self, motor, self.motors[motor])

            # small sanity check, sometimes N is diffrent from the actual number of columns
            # which is known to trouble GUIs like Newplot and PyMCA
            if self.N != len(self.counters):
                print("Watch out! There are %i counters in the scan but SPEC knows only N = %i !!" % (
                len(self.counters), self.N))

            if hasattr(self, 'Epoch'):
                self.tstart = self.Epoch[0]
                self.tend = self.Epoch[-1]
                self.duration = self.tend - self.tstart
                self.time_per_point = self.duration / len(self.Epoch)
# class Scan2D(Scan):
# def __init__(self, spec_file, scan_number_list, verbose = verbose):


class Scan_hdf5(SpecFile):
    """
    Simple class to read extract single scan from bliss files. All the parameters of the scan and the data are read and stored as attributes

    BUT VERY LONG IF H5 file is large (because it reads all nodes at any depth ... TODO to be corrected

    Definition:
    -----------
    Scan(spec_file, scan_numbers, verbose = False)
     > hdf5 file (string) created by BLISS
     > scan_keys   string  WARNING!  single key for the moment!

    # not up to date!
    
    Attributes:
    -----------
    <countername>...data in counter <countername> (see counters for description)
    number..........scan number of the first scan in the list
    scan_numbers....list of all the scans included
    type............scan type
    args............scan arguments (motor start stop npoints counting)
    date............scan start datestamp
    ct..............scan counting time per point
    Qo..............H K L position at start of scan
    M...............MarCCD image file path
    N...............number of counters
    counters........list of counters
    motors..........dictionary of motors and their initial position
    comments........all comments
    tstart, tend....starting and finishing time
    duration........duration in s
    time_per_point..duration per point
    Examples:
    --------
    # read the specfile
    In : sf = SpecFile('./lineup0.dat')
    # read the scan
    In : scan = Scan(sf, 265)

    # learn about the motors
    In : scan.motors
    Out:
    {'Chi': -144.8913,
     'Phi': 176.9778,
     ...
     'xpr3z': -8.8}

    # extract the info on a particular motor
    In : scan.motors['tth']
    Out: 35.042

    # plot two counters vs each others
    In : plot(scan.th,scan.det/scan.IC1)

    author: S. Tardif modified JS Micha
    """
    def __init__(self, spec_file, scan_key, collectallscans=True, onlywirescan=False,
                                                                onlymesh=False,
                                                                verbose=False):

        if verbose: print('********** Beginning of __init__ of scan_hdf5 class')
        if type(spec_file) == str:
            spec_file = SpecFile(spec_file, filetype='hdf5')
        self.file = spec_file.file

        ###  WARNING: single key for the moment!
        if isinstance(scan_key,str):
            scan_number = scan_key
        elif isinstance(scan_key,list):
            scan_number = scan_key[0]

        # recover the names of the motors from the header of the SPEC file (i.e. the SpecFile instance)
        self.__motorslabels__ = spec_file.__motorslabels__  # list of all motors in the experiment
        self.__motorslabelsnospace__ = spec_file.__motorslabelsnospace__  # list of all motors in the experiment
        # prepare the scan-specific attributes
        self.__positions__ = ""  # list the values of all motors
        self.__config__ = ""  # list the values of the UB matrix config
        self.scan_key = scan_key
        
        self.comments = ""

        #print('beginning of __init__ of scan_hdf5')
        selp, _ = getscans_from_hdf5file(spec_file.file)
        print('selp  at __init__  (selected scans)',selp)
        print('scan_key',scan_key)
        tit, data, posmotors, fullpath, scan_date = readdata_from_hdf5key(selp, scan_key, outputdate=True, verbose=verbose)

        if verbose:
            print('tit',tit)
            # print('posmotors',posmotors)
            print('scan_date',scan_date)
            #print('data',data)
            print('fullpath', fullpath)
        # set the data as attributes with the counter name
        for key,val in data.items():

            setattr(self, key, val)

        self.fullpath = fullpath
        
        scanindex= int(scan_key.rsplit('_',1)[-1])
        basepath = os.path.split(fullpath)[0]
        self.scanfolder = os.path.join(basepath, 'scan_%04d'%scanindex)
        self.motors = posmotors
        self.command = tit
        self.scan_date = scan_date

        # small sanity check, sometimes N is diffrent from the actual number of columns
        # which is known to trouble GUIs like Newplot and PyMCA
        # if self.N != len(self.counters):
        #     print("Watch out! There are %i counters in the scan but SPEC knows only N = %i !!" % (
        #     len(self.counters), self.N))

        if hasattr(self, 'epoch'):
            self.tstart = self.epoch[0]
            self.tend = self.epoch[-1]
            self.duration = self.tend - self.tstart
            self.time_per_point = self.duration / len(self.epoch)

    def getmotorslist(self):
        """names of the motors recorded in the scan"""
        if hasattr(self,'motors'):
            return [key for key in self.motors.keys()]
        
    def countersonly(self):
        """names of the counters of the scan (attributes that are neither motors nor scan information)"""
        listmotorsname=self.getmotorslist()
        constantkeys= ['scan_keys','comments','integration_time','fullpath', 'scanfolder','command', 'tstart',
                                                            'tend','duration','time_per_point','file','motors']
        additionalcounters = ['epoch','elapsed_time']
        return [key for key in self.getattributes() if ((key not in listmotorsname+constantkeys) and (not key.startswith('__')))]+additionalcounters

    def getattributes(self):
        """names of all the attributes of the scan"""
        return [key for key in vars(self).keys()]

    def getkeystodata(self):
        """names of the attributes holding data arrays"""
        return [key for key, val in vars(self).items() if isinstance(val, np.ndarray)]

    def getmovingmotors(self):
        """names of the motors moved during the scan (time counters excluded)"""
        wrongmotorlist = ['elapsed_time', 'epoch', 'integration_time']
        listmotorsname=self.getmotorslist()
        allmotors =  [key for key in self.getattributes() if key in listmotorsname]
        return [key for key in allmotors if key not in wrongmotorlist]

    def getpositionmovingmotors(self):
        """positions of the moving motors: {motor name: array}"""
        movm=self.getmovingmotors()
        dictpos={}
        for m in movm:
            dictpos[m]=getattr(self, m)
        return dictpos

    def getinfo(self):
        """information on the scan from its command: type, number of points done and expected, dimension of the data,
        motors and ranges (dict)"""
        setattr(self, 'newattr','None')
        if hasattr(self,'epoch'):
            nbpts = len(self.epoch)
        if hasattr(self,'command'):
            cmdstr = self.command
            lcmd = cmdstr.split()
            if lcmd[0] == 'amesh' or lcmd[0] == 'fscan2d':
                dimfast, dimslow = int(lcmd[4])+1, int(lcmd[8])+1
                motorfast, motorslow = lcmd[1], lcmd[5]
                if lcmd[0] == 'fscan2d':
                    dimfast, dimslow = int(lcmd[8])+1, int(lcmd[4])+1
                    motorfast, motorslow = lcmd[5], lcmd[1]
                # this line is dangerous, better use the motors positions values
                #fastmin, fastmax, slowmin,slowmax = float(lcmd[2]), float(lcmd[3]), float(lcmd[6]), float(lcmd[7])
                valfastmotor=getattr(self,motorfast)
                valslowmotor=getattr(self,motorslow)
                fastmin, fastmax = min(valfastmotor), max(valfastmotor)
                slowmin, slowmax = min(valslowmotor), max(valslowmotor)

                return {'dim': (dimslow, dimfast),
                'fastmotor': motorfast, 
                    'slowmotor': motorslow,
                'fastrange': (fastmin, fastmax),
                'slowrange': (slowmin,slowmax),
                    'scannbpts': nbpts,
                    'nbptsexpected': dimfast*dimslow,
                    'datadim': 2,
                    'nbmovingmotors': 2,
                    'motornames': (motorfast, motorslow),
                    'mapsizemicrons':(np.round(1000*(fastmax-fastmin),decimals=1),
                                    np.round(1000*(slowmax-slowmin),decimals=1)),
                                    'command':self.command,
                                    'scanfolder':self.scanfolder,
                                    'scan_date':self.scan_date}
            elif lcmd[0] in ('ascan'):
                dimfast = int(lcmd[4])+1
                motorfast = lcmd[1]
                # this line is dangerous, better use the motors positions values
                valfastmotor=getattr(self,motorfast)
                fastmin, fastmax = min(valfastmotor), max(valfastmotor)
                return {'dim':(dimfast,),
                'fastmotor':motorfast, 
                    'slowmotor':None,
                'fastrange':(fastmin, fastmax),
                'slowrange':(None, None),
                    'scannbpts':nbpts,
                    'nbptsexpected':dimfast,
                    'datadim':1,
                    'nbmovingmotors':1,
                    'motornames': (motorfast, )}
            elif lcmd[0] in ('loopscan'):
                dimfast = int(lcmd[1])+1

                return {'dim':(dimfast,),
                'fastmotor':None, 
                    'slowmotor':None,
                'fastrange':(None, None),
                'slowrange':(None, None),
                    'scannbpts':nbpts,
                    'nbptsexpected':dimfast,
                    'datadim':1,
                    'nbmovingmotors':0,
                    'motornames': ()}

    def isfinished(self):
        """True if all the points of the scan were measured"""
        dictsr= self.getinfo()
        status=False
        if dictsr["scannbpts"]==dictsr["nbptsexpected"]:
            status= True
        return status
            
    def get2Ddata(self, counter='epoch'):
        """ return 2D arranged data of counter values according to scan command parameters"""
        dictsr= self.getinfo()
        if dictsr['datadim']!=2:
            raise ValueError('Data are not meant to be arranged in 2D')

        data1D = self.getcounterdata(counter)

        if self.isfinished():
            data2D=data1D.reshape(dictsr['dim'])
        else:
            data2D=reshapepartial2D(data1D,(dictsr['dim'][0],-1))
            

        return data2D

    def get2Dposmotor(self,motorname='epoch'):
        """values of motorname (or of a counter) of a 2D scan arranged as a 2D array"""
        dictsr= self.getinfo()
        if dictsr['datadim']!=2:
            raise ValueError('Data are not meant to be arranged in 2D')
        data1D = getattr(self, motorname)

        if self.isfinished():
            data2D=data1D.reshape(dictsr['dim'])
        else:
            data2D=reshapepartial2D(data1D,(dictsr['dim'][0],-1))
            

        return data2D

    def getcounterdata(self, counter='epoch', verbose=0):
        """ return data of a SINGLE counter"""

        dictsr= self.getinfo()
        cc = self.countersonly()

        if isinstance(counter, (tuple, list)):
            selectedcounter = counter[0]
        else:
            selectedcounter = counter

        if verbose: print('cc',cc)
        for _cc in cc:
            if selectedcounter in _cc:
                selectedcounter = _cc
                break
        else:
            raise ValueError('%s is not known for this scan!'%counter)

        #print('selectedcounter', selectedcounter)
        data1D = getattr(self,selectedcounter)

        return data1D

    def buildtitle(self):
        """title of the plots of the scan: command, folder, date and completion"""
        title = '%s\n'%self.command
        title += '%s\n'%self.scanfolder
        title += '%s'%self.scan_date
        dictsr = self.getinfo()
        if dictsr["scannbpts"] == dictsr["nbptsexpected"]:
            title += ' (finished)'
        else:
            title += ' (aborted)'
        return title

    def format_coord(self, x, y):
        """x, y are in extent=None mode (i.e. integer)"""
        dictsr = self.getinfo()
        fmot,smot = dictsr['fastmotor'], dictsr['slowmotor']

        numrows, numcols = self.imglist.shape

        col = int(x+0.5)
        row = int(y+0.5)
        if col>=0 and col<numcols and row>=0 and row<numrows:
            #z = Z[row,col]
            ix_img = self.imglist[row,col]
            val_fmot = self.x2d[row,col]
            val_smot = self.y2d[row,col]
            #return f'x,y ({x:.4f},{y:.4f})  imageindex={ix_img}'
            return f'{fmot},{smot}= {val_fmot:.4f}, {val_smot:.4f}  imageindex={ix_img}'
        else:
            return f'x=%1.4f, y=%1.4f'%(x, y)

    def format_coord_extent(self, x, y):
        """x, y are in extent  mode (i.e. float axis value of motors)"""
        dictsr = self.getinfo()
        fmot,smot = dictsr['fastmotor'], dictsr['slowmotor']

        dims, dimf = dictsr['dim']
        nstepss, nstepsf = dims-1, dimf-1
        
        print(nstepss, nstepsf)
        print(dictsr['fastrange'])
        print(dictsr['slowrange'])
        
        stepfast = (dictsr['fastrange'][1]-dictsr['fastrange'][0])/nstepsf
        stepslow = (dictsr['slowrange'][1]-dictsr['slowrange'][0])/nstepss
        
        col = (x-dictsr['fastrange'][0])/stepfast
        row = (y-dictsr['slowrange'][0])/stepslow
        
        print('row',row)
        print('col',col)
        Icol = round(col)
        Irow = round(row)
        print('round row',Irow)
        print('round col',Icol)

        if Icol>=0 and Icol<dimf and Irow>=0 and Irow<dims:
           
            ix_img = self.imglist[Irow,Icol]

            return f'{fmot},{smot}= {x:.4f}, {y:.4f} row,col=({Irow},{Icol}) image_index={int(ix_img)}'
        else:
            return f'x=%1.4f, y=%1.4f'%(x, y)

    def plot(self, *counter,movingmotors='epoch'):
        
        """plot counters against the moving motor (1D scans) or as maps (2D scans)"""
        nbcounters= len(counter)
        print('nbcounters',nbcounters)
        print('counter',counter)
            
        dictsr = self.getinfo()
        dictposmotors = self.getpositionmovingmotors()
        nbmotors=len(dictposmotors)

        print('nb motors', nbmotors)
        print('moving motors', [key  for key in dictposmotors.keys()])

        if nbmotors == 0:  # loopscan

            motname = 'epoch'
            if movingmotors != 'epoch':
                motname = movingmotors
            
            X = getattr(self, motname)
                
            
            if nbcounters==1:
                title =self.buildtitle()
                Y = self.getcounterdata(counter[0])
                plt.figure()
                plt.plot(X,Y)
                plt.title(title)
                plt.xlabel(motname)
                plt.ylabel(counter[0])
                plt.grid(True)

            else: # multiple subplots

                fig, axs = plt.subplots(nbcounters, sharex=True)
                title = self.buildtitle()
                fig.suptitle(title, fontsize=12)

                for k, cc in enumerate(counter):
                    Y = self.getcounterdata(cc)

                    ctxt=f'\ncounter: {cc}'
    
                    axs[k].plot(X,Y)
                    axs[k].set_title(ctxt)
                    axs[k].set_xlabel(motname)
                    axs[k].set_ylabel(cc)
                    
                print("scan info", self.getinfo())
                return fig, axs

        if nbmotors == 1:
            
            motname = dictsr['fastmotor']
            if motname in (None,'None'):
                X = self.getcounterdata('epoch')
            else:
                X = dictposmotors[motname]
            if movingmotors != 'epoch':
                X = self.getcounterdata(movingmotors)

            if nbcounters==1:
                print('counter fro 1mogtor',counter)
                Y = self.getcounterdata(counter)

                title =self.buildtitle()
                
                plt.figure()
                plt.plot(X,Y)
                plt.title(title)
                plt.xlabel(motname)
                plt.ylabel(counter)
                plt.grid(True)

            else: # multiple subplots

                fig, axs = plt.subplots(nbcounters, sharex=True)
                title = self.buildtitle()
                fig.suptitle(title, fontsize=12)

                for k, cc in enumerate(counter):
                    Y = self.getcounterdata(cc)

                    ctxt=f'\ncounter: {cc}'
    
                    axs[k].plot(X,Y)
                    axs[k].set_title(ctxt)
                    axs[k].set_xlabel(motname)
                    axs[k].set_ylabel(cc)
                    
                print("scan info", self.getinfo())
                return fig, axs

        if dictsr['datadim']==2 and nbmotors==2:
            fmot,smot = dictsr['fastmotor'], dictsr['slowmotor']

            # 1D
            X = dictposmotors[fmot]
            Y = dictposmotors[smot]

            # use extent in imshow to express directly data in motors float position, but format_coord_extent should used
            self.imglist= self.get2Ddata('img_scmos')
            numrows, numcols = self.imglist.shape

            #2D motors
            self.x2d = self.get2Dposmotor(fmot)
            self.y2d = self.get2Dposmotor(smot)

            extent = None
            if self.isfinished():
                nbpts_per_line = dictsr['dim'][1]
                real_x=self.x2d[0]
                real_y=self.y2d[:,0]

                dx = (real_x[1]-real_x[0])/2.
                dy = (real_y[1]-real_y[0])/2.

                extent = [real_x[0]-dx, real_x[-1]+dx, real_y[0]-dy, real_y[-1]+dy]

            # for cc in counter:
            #     Z= self.get2Ddata(cc)

            #     title =self.buildtitle()
            #     title+=f'\ncounter: {cc}'

            #     plt.figure()
            #     plt.imshow(Z, interpolation='nearest', origin='lower', extent=None)#extent)
            #     plt.title(title, size=8)
            #     plt.xlabel(fmot)
            #     plt.ylabel(smot)
            #     plt.grid(True)
            #     plt.gca().format_coord = format_coord #lambda x, y: f"my {counter} coord: ({x:.4f}, {y:.4f})"
            if nbcounters==1:
                fig, axs = plt.subplots(1)
                title = self.buildtitle()
                fig.suptitle(title, fontsize=12)

                cc = counter[0]
                Z= self.get2Ddata(cc)

                ctxt=f'\ncounter: {cc}'

                axs.imshow(Z, interpolation='nearest', origin='lower', extent=extent)
                axs.set_title(ctxt)
                axs.set_xlabel(fmot)
                axs.set_ylabel(smot)
                if not extent:
                    axs.format_coord = self.format_coord
                else:
                    axs.format_coord = self.format_coord_extent
                print("scan info", self.getinfo())
                return fig, axs
            else: # multiple subplots

                fig, axs = plt.subplots(nbcounters, sharex=True, sharey=True)
                title = self.buildtitle()
                fig.suptitle(title, fontsize=12)

                for k, cc in enumerate(counter):
                    Z= self.get2Ddata(cc)

                    ctxt=f'\ncounter: {cc}'
    
                    axs[k].imshow(Z, interpolation='nearest', origin='lower', extent=extent)
                    axs[k].set_title(ctxt)
                    axs[k].set_xlabel(fmot)
                    axs[k].set_ylabel(smot)
                    if not extent:
                        axs[k].format_coord = self.format_coord
                    else:
                        axs[k].format_coord = self.format_coord_extent
                print("scan info", self.getinfo())
                return fig, axs

            #multi = MultiCursor(fig.canvas, axs, color='r', lw=3, horizOn=True)


# listing the scans of a BLISS logfile (getscans_from_hdf5file()) takes about 23 ms per scan on /data
# (5284 scans in 123 s): above HEAVY_LOGFILE_NBSCANS, lighter logfiles are proposed
LISTING_SECONDS_PER_SCAN = 0.023
HEAVY_LOGFILE_NBSCANS = 300


def nb_scans_in_logfile(filename) -> int:
    """number of scans (top level entries) of a BLISS hdf5 logfile, without reading them"""
    with h5py.File(filename, 'r', locking=False) as f:
        return len(f)


def lighter_logfiles(filename, count_scans_max: int = 200) -> list:
    """BLISS logfiles one folder level below that of filename: sample logfiles below the experiment
    logfile (RAW_DATA/<sample>/<proposal>_<sample>.h5), dataset logfiles below a sample logfile
    (<sample>/<dataset>/<dataset>.h5). Detector files (in scanNNNN folders, e.g. eiger4m_0000.h5) are not listed.

    :param count_scans_max: number of scans of each file counted only if there are at most that many files
    :return: list of (fullpath, nb of scans or None), most recent first
    """
    folder = os.path.dirname(os.path.abspath(filename))
    found = []
    for entry in os.scandir(folder):
        if not entry.is_dir() or re.fullmatch(r'scan\d+', entry.name):
            continue
        try:
            names = os.listdir(entry.path)
        except OSError:
            continue
        found += [os.path.join(entry.path, name) for name in names if name.endswith('.h5')]
    found.sort(key=os.path.getmtime, reverse=True)
    results = []
    for path in found:
        nbscans = None
        if len(found) <= count_scans_max:
            try:
                nbscans = nb_scans_in_logfile(path)
            except OSError:  # being written, or not an hdf5 file
                continue
        results.append((path, nbscans))
    return results


def scan_folder(datasetfile, scanindex):
    """folder of the files of a scan of a BLISS dataset logfile (<dataset>/scanNNNN, e.g. images),
    None if it does not exist"""
    folder = os.path.join(os.path.dirname(str(datasetfile)), 'scan%04d' % int(scanindex))
    return folder if os.path.isdir(folder) else None


def path_from_raw_data(path) -> str:
    """part of path from its RAW_DATA folder (whole path if it has no RAW_DATA folder)"""
    path = str(path)
    index = path.find('RAW_DATA')
    return path[index:] if index >= 0 else path


def is_scan1D_command(command: str) -> bool:
    """True for scans along one or several motors with one series of points: ascan, a2scan, ..., aNscan,
    dscan, d2scan, ..., fscan (not amesh, fscan2d, loopscan, timescan, ct)"""
    words = command.split()
    return bool(words) and re.fullmatch(r'[ad]\d*scan|fscan', words[0]) is not None


def scan1D_motors(command: str) -> list:
    """motors of a 1D scan command (see is_scan1D_command()):
    'a2scan xech 0 1 yech 0 1 10 0.1' -> ['xech', 'yech'], 'fscan xech 0 0.01 50 0.1' -> ['xech']"""
    words = command.split()
    if not is_scan1D_command(command):
        return []
    if words[0] == 'fscan':
        return words[1:2]
    nbmotors = int(words[0][1:-4] or 1)  # a2scan -> 2
    return [words[1 + 3 * k] for k in range(nbmotors) if 1 + 3 * k < len(words)]


def find_image_counter(counters):
    """name of the counter of image numbers (img, img_scmos, img_cam, ...) among counters, None if none"""
    return next((name for name in counters if name.lower().startswith('img')), None)


MONITOR_COUNTERS = ('mon', 'i0', 'io')  # names of the monitor counter (case insensitive), by priority


def find_monitor_counter(counters):
    """name of the monitor counter among counters (names of the measurement group of a BLISS scan):
    one of MONITOR_COUNTERS (case insensitive), else the first name containing 'mon' (e.g. ct2_mon), else None"""
    names = list(counters)
    lower = [name.lower() for name in names]
    for candidate in MONITOR_COUNTERS:
        if candidate in lower:
            return names[lower.index(candidate)]
    return next((name for name, low in zip(names, lower) if 'mon' in low), None)


def getmeshscan_from_hdf5file(filename, verbose:int=0):
    """mesh scans of a BLISS hdf5 file (see getscans_from_hdf5file())"""
    return getscans_from_hdf5file(filename, collectallscans=False,
                                    onlymesh=True,
                                    verbose=verbose)[0]

def getwirescan_from_hdf5file(filename, verbose:int=0):
    """wire scans (DAXM) of a BLISS hdf5 file (see getscans_from_hdf5file())"""
    return getscans_from_hdf5file(filename, collectallscans=False, onlywirescan=True,
                                    verbose=verbose)[0]

def getall_from_hdf5file(
    filename,
    verbose: int = 0,
    n_last: int = None,
    node_prefix: str = None,
    node_substrings: list = None,
    substrings_logic: str = "OR",
    exclude_substrings: list = None,  # New parameter
    node_filter=None
):
    """all the scans of a BLISS hdf5 file, or the n_last ones, filtered by the names of their nodes (prefix,
    substrings to include or exclude, node_filter)"""
    return getscans_from_hdf5file(
        filename,
        collectallscans=False,
        onlywirescan=False,
        collectall=True,
        verbose=verbose,
        n_last=n_last,
        node_prefix=node_prefix,
        node_substrings=node_substrings,
        substrings_logic=substrings_logic,
        exclude_substrings=exclude_substrings,  # Pass to getscans_from_hdf5file
        node_filter=node_filter
    )


def getscans_from_hdf5file(
    filename,
    verbose: int = 0,
    collectallscans: bool = True,
    onlywirescan: bool = False,
    onlymesh: bool = False,
    collectall: bool = False,
    n_last: int = None,
    time_attr: str = "start_time",
    node_prefix: str = None,
    node_substrings: list = None,
    substrings_logic: str = "OR",
    exclude_substrings: list = None,
    node_filter=None,
    onlyscan1D: bool = False
):
    """
    Retrieve and filter scan properties from an HDF5 file, with support for sorting by recency,
    filtering by node name prefix/substrings, and excluding nodes with specific substrings.

    Args:
        exclude_substrings (list, optional): Exclude nodes containing any of these substrings. Defaults to None.
        node_filter (function, optional): function(node name) -> bool, nodes kept if True. Defaults to None.
        onlyscan1D (bool, optional): only scans along motors (ascan, a2scan, ..., dscan, fscan, see
            is_scan1D_command()). Defaults to False.
    """
    if collectallscans:
        onlymesh = False
        onlywirescan = False
        onlyscan1D = False

    if verbose > 0:
        print(f"\n ***** In getscans_from_hdf5file (logfile_reader) filename is {filename}")

    _, ext = filename.rsplit('.', 1)
    headname, ffname = os.path.split(filename)

    with h5py.File(filename, 'r', locking=False) as f:
        # Step 1: Collect all nodes and their start_time, filtered by prefix, substrings, and exclusion
        nodes_with_time = []
        for name, obj in f.items():
            # Skip nodes that don't match the prefix (if specified)
            if node_prefix is not None and not name.startswith(node_prefix):
                continue

            # Skip nodes that match any exclude_substrings (if specified)
            if exclude_substrings is not None and any(exclude in name for exclude in exclude_substrings):
                continue

            # Skip nodes rejected by node_filter (if specified)
            if node_filter is not None and not node_filter(name):
                continue

            # Skip nodes that don't match the substring logic (if specified)
            if node_substrings is not None:
                if substrings_logic == "OR":
                    if not any(substring in name for substring in node_substrings):
                        continue
                elif substrings_logic == "AND":
                    if not all(substring in name for substring in node_substrings):
                        continue
                else:
                    raise ValueError("substrings_logic must be 'AND' or 'OR'")

            start_time = None
            if isinstance(obj, h5py.Group):
                if time_attr in obj:
                    try:
                        start_time = obj[time_attr][()] if isinstance(obj[time_attr], h5py.Dataset) else obj[time_attr]
                    except:
                        start_time = None
                elif time_attr in obj.attrs:
                    start_time = obj.attrs[time_attr]
            if start_time is not None:
                nodes_with_time.append((name, start_time))

        # Rest of the function remains unchanged
        nodes_with_time.sort(key=lambda x: x[1], reverse=True)
        listprops = []
        allprops = []
        processed_nodes = 0

        for name, start_time in nodes_with_time:
            if n_last is not None and processed_nodes >= n_last:
                break

            _key = name
            objlink = f.get(_key, getlink=True)
            props = None
            isselected = False

            if isinstance(objlink, h5py._hl.group.ExternalLink):
                lowlevelpath = objlink.filename
                if verbose > 1:
                    print(f'key = {_key} is External link to {lowlevelpath}')
                foundfile = findlowesthdf5file(lowlevelpath, mainfolder=headname)
                if foundfile:
                    _modified_key = _key.rsplit('_', 1)[-1]
                    props, isselected = getscanprops_lowest_hdf5(
                        foundfile, _modified_key,
                        collectallscans=collectallscans,
                        onlymesh=onlymesh,
                        onlywirescan=onlywirescan,
                        collectall=collectall,
                        onlyscan1D=onlyscan1D
                    )
            elif isinstance(objlink, h5py._hl.group.HardLink):
                if verbose > 1:
                    print(f'key = {_key} is Hard link to')
                props, isselected = getscanprops_lowest_hdf5(
                    filename, _key,
                    collectallscans=collectallscans,
                    onlymesh=onlymesh,
                    onlywirescan=onlywirescan,
                    collectall=collectall,
                    onlyscan1D=onlyscan1D
                )

            if props is not None:
                allprops.append(props)
            if isselected:
                listprops.append(props)
            processed_nodes += 1

        if listprops == []:
            print('\n\n*******\n!! No scan in the file: %s\n**********' % filename)
            print(f'with filter: onlymesh: {onlymesh}, onlywirescan: {onlywirescan}, collectallscans: {collectallscans}')
            return [], []  # (selected scans, all scans) as below: callers unpack two lists

        ar_lp = np.array(listprops, dtype=object)
        s_ix = np.argsort(ar_lp[:, 3])
        sortedlistprops = ar_lp[s_ix]

        ar_lpall = np.array(allprops, dtype=object)
        s_ix2 = np.argsort(ar_lpall[:, 3])
        sortedlistallprops = ar_lpall[s_ix2]

        if isinstance(sortedlistprops, tuple):
            arrayprops = sortedlistprops[0]
            return arrayprops, sortedlistallprops
        else:
            return sortedlistprops, sortedlistallprops

# def getall_from_hdf5file(filename, verbose:int=0):
#     return getscans_from_hdf5file(filename, collectallscans=False, onlywirescan=False,collectall=True,
#                                     verbose=verbose)

# def getscans_from_hdf5file(filename, verbose:int=0, collectallscans:bool=True, onlywirescan:bool=False, onlymesh:bool=False,
#                            collectall:bool=False):

#     if collectallscans:
#         onlymesh=False
#         onlywirescan=False

#     if verbose>0: print(f"\n ***** In getscans_from_hdf5file (logfile_reader) filename is {filename}")
#     _,ext = filename.rsplit('.',1)
#     headname, ffname = os.path.split(filename)

#     #os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"   old style
#     # better use silx.io
#     with h5py.File(filename, 'r', locking=False) as f:

#         listkeys = [kk for kk in f.keys()]
#         if verbose>0:
#             print(f'filename: %s \n found {len(listkeys)} hdf5 keys:'%filename)
#             if len(listkeys)>10:    
#                 print(listkeys[:10], '...')
#             else:
#                 print(listkeys)
#         nbkeys = len(listkeys)
        
#         # if key =   #########_int.int  then it is a pointer to a file ########.h5
#         # if key =   int.int    this file contains truly the data
#         #  #########   =  collectionname_datasetname
#         listprops = []   # selected props
#         allprops = []
#         idx_key=0
#         while idx_key<nbkeys:
#             _key = listkeys[idx_key]
#             objlink = f.get(_key, getlink=True)
#             props = None
#             isselected = False
#             if isinstance(objlink, h5py._hl.group.ExternalLink):
                
#                 lowlevelpath = objlink.filename
#                 if verbose>1: print('key = %s is External link to %s'%(_key,lowlevelpath))
#                 foundfile = findlowesthdf5file(lowlevelpath,mainfolder=headname)
#                 if foundfile:
#                     # removing string before _interger.integer
#                     _modified_key = _key.rsplit('_',1)[-1]
#                     props, isselected = getscanprops_lowest_hdf5(foundfile, _modified_key,
#                                                 collectallscans=collectallscans,
#                                                 onlymesh=onlymesh,
#                                                 onlywirescan=onlywirescan,
#                                                 collectall=collectall)
#             elif isinstance(objlink, h5py._hl.group.HardLink):
#                 if verbose>1: print('key = %s is Hard link to '%(_key))
#                 props, isselected = getscanprops_lowest_hdf5(filename, _key,
#                                                             collectallscans=collectallscans,
#                                                             onlymesh=onlymesh,
#                                                             onlywirescan=onlywirescan, collectall=collectall)
#             if props is not None:
#                 allprops.append(props)
#             if isselected:
#                 listprops.append(props)
#             idx_key+=1

#     #print('allprops',allprops)
#     if listprops == []:
#         #wx.MessageBox('No mesh scan in the file: %s'%filename,'INFO')
#         print('\n\n*******\n!! No scan in the file: %s\n**********'%filename)
#         print(f'with filter: onlymesh :{onlymesh}, onlywirescan: {onlywirescan}, collectallscans: {collectallscans}')
#         return []

#     # sorting by increasing date
#     ar_lp = np.array(listprops, dtype=object)
#     s_ix=np.argsort(ar_lp[:,3])
#     sortedlistprops = ar_lp[s_ix]
#     #print('sortedlistprops',sortedlistprops)

#     # sorting by increasing date
#     ar_lpall = np.array(allprops, dtype=object)
#     s_ix2=np.argsort(ar_lpall[:,3])
#     sortedlistallprops = ar_lpall[s_ix2]
#     #print('sortedlistprops',sortedlistprops)

#     if isinstance(sortedlistprops,tuple):
#         arrayprops = sortedlistprops[0]
#         return arrayprops, sortedlistallprops
#     else:
#         return sortedlistprops, sortedlistallprops


def findlowesthdf5file(filename, mainfolder='.', verbose:int=0):
    """ find the hdf5 file at the lowest level pointing to data

    note: To be improved to consider relative path
    """
    foundfile = None
    _, ffname = os.path.split(filename)
    absfolder = os.path.abspath(mainfolder)
    relativepath = os.path.join(absfolder,filename)
    if verbose>0:
        print('filename',filename)
        print('relativepath', relativepath)
        print('ffname',ffname)
        print('absfolder',absfolder)
    if os.path.exists(relativepath): # relative path from current folder
        foundfile = relativepath
    elif ffname in os.listdir(absfolder): #local folder
        foundfile = os.path.join(absfolder,ffname)
    if verbose>0:
        print('foundfile',foundfile)
    return foundfile

def get_allkeys_blissdataset(filename, selectmotors=(), only_mpxcdte_data=True):
    """get all keys (scan or ct) from an hdf5 file generated by BLISS 
    
    return lists of keys and properties:  listall (scans + cts), listscans, listcts"""
    #os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
    listscans = []
    listcts = []
    listall = []

    hdf5folder, h5file = os.path.split(filename)

    res = getall_from_hdf5file(filename)   # scans and ct

    with h5py.File(filename, 'r', locking=False) as f:

        for elem in res[0]:
            #print('elem',elem)
            kkey,scanindex,jj,sdate,edate, longcommand, localhdf5file = elem
            fullcommand = longcommand.split(kkey)[-1].strip()
            scantype = fullcommand.split(' ')[0]
            #print(scantype)
            if jj != '1':
                print(elem)
            strmotors = ''
            foundmotors=False
            for pm in selectmotors:
                if pm in fullcommand:
                    strmotors+=' '+pm
                    foundmotors = True
            if len(strmotors)>1:
                motors = strmotors[1:]
            else: # ct or sct
                motors = ''

            #imagefolder = os.path.join(pathHDF5.split('/RAW_DATA/')[1].rsplit('/',1)[0],'scan%04d'%int(scanindex))
            imagefolder = os.path.join(os.path.split(hdf5folder)[1].rsplit('/',1)[0], 'scan%04d'%int(scanindex))
            #imagefolder = localhdf5file

            datasetdata = [sdate,edate, kkey,fullcommand,scanindex,scantype, motors, localhdf5file, imagefolder]

            i_scan = '%s.%s'%(scanindex, jj)
            if scantype in ('ct'):
                if only_mpxcdte_data:
                    if 'mpxcdte' in f[i_scan]['measurement']:
                        listcts.append(datasetdata)
                        listall.append(datasetdata)
                else:
                    listcts.append(datasetdata)
                    listall.append(datasetdata)

            if not foundmotors:
                continue
            if scantype in ('ascan','amesh','loopscan','a2scan','fscan2d','fscan'):
                if only_mpxcdte_data:
                    if 'mpxcdte' in f[i_scan]['measurement']:
                        listscans.append(datasetdata)
                        listall.append(datasetdata)
                else:
                    listscans.append(datasetdata)
                    listall.append(datasetdata)
    return listall, listscans, listcts

def getscanprops_lowest_hdf5(filename, key,
                            collectallscans=True, onlymesh=False,
                            onlywirescan=False,
                            verbose:int=0,
                            collectall=False,
                            onlyscan1D=False):
    """ get scan properties from hdf5 file and filter optionally wrt scan type (mesh or wirescan)"""
    _, ext = filename.rsplit('.', 1)
    headname, ffname = os.path.split(filename)

    with h5py.File(filename, 'r', locking=False) as f:
        idx, postfix = key.split('.')
        if verbose > 0:
            print(f'reading key {key}')

        if h5py.__version__ < '3.0':
            scancommand = f['%s.%s' % (idx, postfix)]['title'].value
            startdate = f['%s.%s' % (idx, postfix)]['start_time'].value
            enddate = f['%s.%s' % (idx, postfix)]['end_time'].value
        else:
            scancommand = f['%s.%s' % (idx, postfix)]['title'][()].decode('UTF-8')
            startdate = f['%s.%s' % (idx, postfix)]['start_time'][()].decode('UTF-8')
            startdate = datetime.datetime.fromisoformat(startdate).strftime('%Y-%m-%dT%H:%M:%S')
            try:
                enddate = f['%s.%s' % (idx, postfix)]['end_time'][()].decode('UTF-8')
                enddate = datetime.datetime.fromisoformat(enddate).strftime('%Y-%m-%dT%H:%M:%S')
            except:
                enddate = startdate

        # Read end_reason from the node (dataset or attribute)  h5py > 3.0
        end_reason = None
        node_path = f'%s.%s' % (idx, postfix)
        if node_path in f:
            node = f[node_path]
            if 'end_reason' in node:
                try:
                    end_reason = node['end_reason'][()].decode('UTF-8') if isinstance(node['end_reason'][()], bytes) else node['end_reason'][()]
                except:
                    end_reason = None
            elif 'end_reason' in node.attrs:
                end_reason = node.attrs['end_reason']

        # read samplename
        try:
            samplename = f['%s.%s' % (idx, postfix)]['sample/name'][()]
        except:
            samplename = ''

        props = None
        isselected = False

        if verbose > 0:
            print('scancommand', scancommand)
            print('startdate', startdate)
            print('end_reason', end_reason)

        if onlymesh:
            if any(cmd in scancommand for cmd in ("amesh", 'fscan2d')):
                keyfilename = ffname[:-3]  # removing .h5
                props = ['%s_%s' % (keyfilename, idx), idx, postfix, startdate, enddate, '%s_%s %s' % (keyfilename, idx, scancommand), filename, end_reason, samplename]
                isselected = True
        elif onlyscan1D:
            if is_scan1D_command(scancommand):
                keyfilename = ffname[:-3]  # removing .h5
                props = ['%s_%s' % (keyfilename, idx), idx, postfix, startdate, enddate, '%s_%s %s' % (keyfilename, idx, scancommand), filename, end_reason, samplename]
                isselected = True
        elif onlywirescan:
            if any(cmd in scancommand for cmd in ("yf", "zf")):
                keyfilename = ffname[:-3]  # removing .h5
                props = ['%s_%s' % (keyfilename, idx), idx, postfix, startdate, enddate, '%s_%s %s' % (keyfilename, idx, scancommand), filename, end_reason, samplename]
                isselected = True
        elif collectallscans:
            if any(cmd in scancommand for cmd in ("loopscan", "ascan", "a2scan", "amesh", 'fscan2d', 'fscan')):
                keyfilename = ffname[:-3]  # removing .h5
                props = ['%s_%s' % (keyfilename, idx), idx, postfix, startdate, enddate, '%s_%s %s' % (keyfilename, idx, scancommand), filename, end_reason, samplename]
                isselected = True
        elif collectall:
            if any(cmd in scancommand for cmd in ("loopscan", "ascan", "a2scan", "amesh", 'fscan2d', 'fscan', "ct")):
                keyfilename = ffname[:-3]  # removing .h5
                props = ['%s_%s' % (keyfilename, idx), idx, postfix, startdate, enddate, '%s_%s %s' % (keyfilename, idx, scancommand), filename, end_reason, samplename]
                isselected = True

    return props, isselected

# def getscanprops_lowest_hdf5(filename, key, collectallscans=True, onlymesh=False, onlywirescan=False, verbose:int=0, collectall=False):
#     """ get scan properties from hdf5 file and filter optionally wrt scan type (mesh or wirescan)"""
#     #print('\n\nterminal hdf5 file')
#     _,ext = filename.rsplit('.',1)
#     headname, ffname = os.path.split(filename)

#     # os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
#     with h5py.File(filename, 'r', locking=False) as f:

#         idx, postfix = key.split('.')
#         #print('reading key %s'%key)
        
#         if h5py.__version__<'3.0':
#             #maybe [()] is enough without decoding
#             scancommand = f['%s.%s'%(idx,postfix)]['title'].value
#             startdate = f['%s.%s'%(idx,postfix)]['start_time'].value
#             enddate = f['%s.%s'%(idx,postfix)]['end_time'].value
#         else:
#             #print('%s.%s'%(idx,postfix))
#             scancommand = f['%s.%s'%(idx,postfix)]['title'][()].decode('UTF-8')
#             startdate = f['%s.%s'%(idx,postfix)]['start_time'][()].decode('UTF-8')
#             startdate = datetime.datetime.fromisoformat(startdate).strftime('%Y-%m-%dT%H:%M:%S')
#             try:
#                 enddate = f['%s.%s'%(idx,postfix)]['end_time'][()].decode('UTF-8')
#                 enddate = datetime.datetime.fromisoformat(enddate).strftime('%Y-%m-%dT%H:%M:%S')
#             except:
#                 enddate = startdate
        
#         props = None

#         if verbose>0:
#             print('scancommand',scancommand)
#             print('startdate',startdate)
#         isselected = False
#         if onlymesh:
#             if any(cmd in scancommand for cmd in ("amesh", 'fscan2d')):
#                 keyfilename = ffname[:-3]  #  removing .h5
#                 props=['%s_%s'%(keyfilename,idx),idx, postfix, startdate, enddate, '%s_%s %s'%(keyfilename, idx, scancommand), filename]
#                 isselected=True
#         elif onlywirescan:
#             if any(cmd in scancommand for cmd in ("yf", "zf")):
#                 keyfilename = ffname[:-3]  #  removing .h5
#                 props=['%s_%s'%(keyfilename,idx),idx, postfix, startdate, enddate, '%s_%s %s'%(keyfilename, idx, scancommand), filename]
#                 isselected=True
#         elif collectallscans:
#             if any(cmd in scancommand for cmd in ("loopscan", "ascan", "a2scan", "amesh", 'fscan2d','fscan')):
#                 keyfilename = ffname[:-3]  #  removing .h5
#                 props=['%s_%s'%(keyfilename,idx),idx, postfix, startdate, enddate, '%s_%s %s'%(keyfilename, idx, scancommand), filename]
#                 isselected=True
#         elif collectall:
#             if any(cmd in scancommand for cmd in ("loopscan", "ascan", "a2scan", "amesh", 'fscan2d','fscan',"ct")):
#                 keyfilename = ffname[:-3]  #  removing .h5
#                 props=['%s_%s'%(keyfilename,idx),idx, postfix, startdate, enddate, '%s_%s %s'%(keyfilename, idx, scancommand), filename]
#                 isselected=True
#     return props, isselected

def ReadSpec(fname, scan, outputdate=False):
    """
    Procedure very based on that of Vincent Favre-Nicolin (ESRF) procedure

    :param scan: scan index (integer)
    
    return :
    spec command (str), dict of data (key=counter name, val= values), and optionnaly [date (str)]
    """
    f = open(fname, "r")

    print('ReadSpec of IOLaueTools.py')

    s = "#S %d" % scan
    title = 0

    bigmca = []
    # spec command with motors, steps and exposure
    while 1:
        title = f.readline()
        if s == title[0 : len(s)]:
            break
        if len(title) == 0:
            break
    print(title)
    # date -----------------
    date = 'unknown'
    s = "#D"
    while 1:
        line = f.readline()
        if s == line[0:len(s)]:
            date = line[3:]
            break
        if len(line) == 0:
            break
    # data   (dict with key= counter column name) -------------
    s = "#L"
    coltit = 0

    while 1:
        coltit = f.readline()
        if s == coltit[0 : len(s)]:
            break
        if len(coltit) == 0:
            break
    d = {}
    coltit = coltit.split()
    for i in list(range(1, len(coltit))):
        d[coltit[i]] = []

    ii = 0
    while 1:  # reading data
        l = f.readline()
        if len(l) < 2:
            break

        if l[:2] == "#C":            
            # deal with#C Thu Feb 25 23:54:05 2021.  Erreur com with laueT.
            if 'Erreur com' in l:
                print('line error #C :', l)
                continue
            elif not l.startswith("#C tiltcomp:"):
                print("Scan aborted after %d point(s)" % ii)
                break
            else:
                print(l)
        if l[0] == "#":
            continue
        l = l.split()
        # print "l",l
        #         print "coltit", coltit
        # print "nb columns",len(coltit)-1
        if l[0] != "@A":
            for i in list(range(1, len(coltit))):
                d[coltit[i]].append(float(l[i - 1]))
        else:
            # print "reading mca data array for one point"
            bill = np.zeros((128, 16))  # 2048=128*16
            mcadata = []
            l[-1] = l[-1][:-1]
            mcadata.append(np.array(l[1:]))
            bill[0] = np.array(np.array(l[1:]), dtype=np.int16)
            # fist line has its first element = '@A'
            if ii % 10 == 0:
                print("%d" % ii)
            for k in list(range(1, 127)):  # first and last line off , each line contains 16 integers
                l = f.readline()

                l = l.split()
                l[-1] = l[-1][:-1]
                mcadata.append(np.array(l[:16]))
                # print "uihuihui ",k,"   ",array(l)
                bill[k] = np.array(np.array(l[:16]), dtype=np.int16)
            # last line doesn't finish with \
            l = f.readline()
            l = l.split()
            # print array(l)
            mcadata.append(np.array(l))
            bill[-1] = np.array(np.array(l), dtype=np.int16)

            # bill=array(mcadata,dtype=uint16)
            bigmca.append(np.ravel(bill))
            ii += 1

            d["mca"] = np.array(bigmca)

    nb = len(d[coltit[1]])  # nb of points
    # print "nb",nb
    for i in list(range(1, len(coltit))):
        a = np.zeros(nb, dtype=float)
        for j in list(range(nb)):
            a[j] = d[coltit[i]][j]
        d[coltit[i]] = copy.deepcopy(a)
    f.close()
    if outputdate:
        return title, d, date
    else:
        return title, d

def reshapepartial2D(d, targetdim):
    """ reshape 1D data of size n to 2D one: targetdim where n < targetdim[0]*targetdim[1]
    targetdim[0] is the fastmotor axis dim size
    
    note: similar to to2Darray
    """
    dimfast = targetdim[0]
    n= len(d)

    nblines = n//dimfast
    ddd = d[:nblines*dimfast].reshape((-1,dimfast))
    #print('ddd',ddd)
    lastline = np.zeros(dimfast, dtype=d.dtype)
    toadd = d[nblines*dimfast:]
    nadd = len(toadd)
    lastline[:nadd]=toadd
    #print(lastline)
    return np.concatenate((ddd,[lastline]), axis=0)       
    
def plot2Dmultiple(self, counters=['epoch','mon']):
    """maps of several counters of a 2D scan"""
    dictsr= self.getinfo()
    title = '%s\n'%self.command
    title += '%s\n'%self.scanfolder
    title += '%s'%self.scan_date
    if dictsr["scannbpts"]==dictsr["nbptsexpected"]:
        title+=' (finished)'
    else:
        title+=' (aborted)'
    
    mdata2D=[]
    for cc in counters:
        data1D = getattr(self,cc)
        
        if dictsr["scannbpts"]==dictsr["nbptsexpected"]:
            data2D=data1D.reshape(dictsr['dim'])
        else:
            data2D=reshapepartial2D(data1D,(dictsr['dim'][0],-1))
            
        mdata2D.append(data2D)
        
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2)
    fig.suptitle(title)
    for _ax, _2d in zip((ax1,ax2,ax3,ax4), mdata2D):
        _ax.imshow(_2d,origin='lower', interpolation='nearest')


    for ax in fig.get_axes():
        ax.label_outer()
    #plt.xlabel(dictsr['fastmotor'])
    #plt.ylabel(dictsr['slowmotor'])


def parsehdf5time(strtime:str):
    """ parse time in hdf5 from bliss file
    Return  ascii time, epoch time"""
    sd, _ = strtime.split('+')
    da, ho = sd.split('T')
    yy, mm, dd = da.split('-')
    hh, mi, sec = ho.split(':')
    starttime = time.strptime('%s %s %s %s:%s:%s'%(yy, mm, dd, hh, mi, sec[:2]), '%Y %m %d %H:%M:%S')
    return time.asctime(starttime), time.mktime(starttime)


def read_fullcommand(fullcommand:str)->dict:
    """convert a BLISS str command to dict
    
    example: 'amesh xech 9.12759 9.15760 30 yech -1.51773 -1.2 22 .1'
    {'fastmotor': 'xech', 'fmotmin': 9.12759, 'fmotmax': 9.1576, 'fmotnbsteps': 30,
    'slowmotor': 'yech', 'smotmin': -1.51773, 'smotmax': -1.2, 'smotnbsteps': 22,
    'expotime': 0.1}

    Common keys added for any scan type (to be used to shape a map of images):
    'npts_fast', 'npts_slow' (nb of points, i.e. images, along fast and slow axes; npts_slow=1 for 1D scan),
    'scandim' (2 for 2D raster scan, 1 for 1D scan, 0 for unknown command e.g. 'ct')
    Extra trailing arguments are ignored. Raise ValueError if too few arguments.
    """
    sc = fullcommand.split()
    scancommand = sc[0]

    nbargs_min = {'amesh': 10, 'dmesh': 10, 'fscan2d': 11, 'ascan': 6, 'dscan': 6, 'fscan': 7,
                  'a2scan': 9, 'd2scan': 9}
    if scancommand not in nbargs_min:
        return {'scancommand': scancommand, 'scandim': 0}
    if len(sc) < nbargs_min[scancommand]:
        raise ValueError(f'Too few arguments in scan command: {fullcommand}')

    if scancommand in ('amesh','dmesh'):
        listparams = ('fastmotor', 'fmotmin', 'fmotmax', 'fmotnbsteps',
                    'slowmotor', 'smotmin', 'smotmax', 'smotnbsteps', 'expotime')
        
        listfmt = (str, float, float, int,
                    str, float, float, int, float)
        
        dict_command = {key: fmt.__call__(value) for key, value, fmt in zip(listparams,sc[1:], listfmt)}
    
    elif scancommand in ('fscan2d',):
        # fscan2d slow_motor slow_start slow_step slow_npoints fast_motor fast_start fast_step fast_npoints acq_time ...
        # (first motor is the slow one; arg[3] and arg[7] are nb of images)
        listparams = ('slowmotor', 'smotmin', 'smotstep', 'smotnbsteps',
                      'fastmotor', 'fmotmin', 'fmotstep', 'fmotnbsteps',
                    'expotime','unknown')
        listfmt = (str, float, float, int,
                    str, float, float, int, float, float)
        
        dict_command = {key: fmt.__call__(value) for key, value, fmt in zip(listparams,sc[1:], listfmt)}

        dict_command['smotnbsteps']-=1
        dict_command['fmotnbsteps']-=1
        # last positions (the step was returned as smotmax and fmotmax before Oct. 2026)
        dict_command['smotmax'] = dict_command['smotmin'] + dict_command['smotstep'] * dict_command['smotnbsteps']
        dict_command['fmotmax'] = dict_command['fmotmin'] + dict_command['fmotstep'] * dict_command['fmotnbsteps']
        
    elif scancommand in ('ascan','dscan'):
        listparams = ('fastmotor', 'fmotmin', 'fmotmax', 'fmotnbsteps', 'expotime')
        
        listfmt = (str, float, float, int, float)
        
        dict_command = {key: fmt.__call__(value) for key, value, fmt in zip(listparams,sc[1:], listfmt)}
    
    elif scancommand in ('fscan',):
        # fscan motor start step npoints acq_time ... (arg[3] is nb of images)
        listparams = ('fastmotor', 'fmotmin', 'fmotstep', 'fmotnbsteps', 'expotime', 'unknown')
        
        listfmt = (str, float, float, int, float, float)
        
        dict_command = {key: fmt.__call__(value) for key, value, fmt in zip(listparams,sc[1:], listfmt)}
        dict_command['fmotnbsteps']=dict_command['fmotnbsteps']-1
        dict_command['fmotmax'] = dict_command['fmotmin'] + dict_command['fmotstep'] * dict_command['fmotnbsteps']
    
    elif scancommand in ('a2scan','d2scan'):
        listparams = ('fastmotor', 'fmotmin', 'fmotmax',
                    'slowmotor', 'smotmin', 'smotmax', 'fmotnbsteps', 'expotime')
        
        listfmt = (str, float, float,
                    str, float, float, int, float)
        
        dict_command = {key: fmt.__call__(value) for key, value, fmt in zip(listparams,sc[1:], listfmt)}
        
    dict_command['scancommand']=scancommand

    # fmotnbsteps and smotnbsteps are nb of intervals (nb of points - 1)
    dict_command['npts_fast'] = dict_command['fmotnbsteps'] + 1
    if scancommand in ('amesh', 'dmesh', 'fscan2d'):
        dict_command['npts_slow'] = dict_command['smotnbsteps'] + 1
        dict_command['scandim'] = 2
    else:
        dict_command['npts_slow'] = 1
        dict_command['scandim'] = 1
            
    return dict_command

def build_dict_scan_from_imagefile(filepath:int, pdf:"PandasDataFrame", CCDLabel:str='sCMOS')->dict:
    """information on the scan of an image file (BLISS command found from the date of the sCMOS image in
    the table of the scans pdf)"""
    blisscommand, imagedate, pdf_idx = IOimage.fromscmosdate2blisscommand(filepath, pdf)
    if isinstance(pdf_idx, int):
        return build_dict_scan(pdf_idx, pdf, CCDLabel=CCDLabel)

def build_dict_scan(item_idx:int, pdf:"PandasDataFrame", CCDLabel:str='sCMOS',verbose:int=0)->dict:
    """build dict of scan parameters from parsed item pandas dataframe object
    
    from 'fullcommand' key of pdf, keys of output dictionnary:
        'scantype' will be set to either 'map' (2D raster scan), 'ascan' (1D scan), 'a2scan' or 'daxm' (ascan of zf or yf)
        'listindices', 'nbimagesperline', 'mapdimensions' will be set automatically
    """

    dict_scan = {}

    try:
        fullcommand = pdf['fullcommand'][item_idx]
    except KeyError:
        GT.printyellow(f'Unknown key {item_idx} !!')
        return dict_scan

    dict_scan['scantype'] = None
    dict_command = read_fullcommand(fullcommand)

    if dict_command['scancommand'] == 'amesh':
        mapdimensions=dict_command['fmotnbsteps']+1, dict_command['smotnbsteps']+1
        dict_scan['scantype'] = 'map'

    elif dict_command['scancommand'] == 'fscan2d':
        mapdimensions=dict_command['fmotnbsteps']+1, dict_command['smotnbsteps']+1
        dict_scan['scantype'] = 'map'
        
    elif dict_command['scancommand'] in ('fscan', 'ascan'):
        
        mapdimensions=dict_command['fmotnbsteps']+1,1
        
        if dict_command['fastmotor'] in ('zf, yf'):
            dict_scan['scantype'] = 'daxm'
        else:
            dict_scan['scantype'] = 'ascan'
        
    elif dict_command['scancommand'] == 'a2scan':
        mapdimensions=dict_command['fmotnbsteps']+1,1
        dict_scan['scantype'] = 'a2scan'
    else:
        return dict_scan

    for key in ('start_time', 'end_time','sample_dataset_scanindex', 'fullcommand',
                                                  'scanindex','motors','localhdf5file','imagefolder', 'endreason','samplename'):
        dict_scan[key] = pdf[key][item_idx]

    dict_scan['folder'] = dict_scan['imagefolder']
    concat_sample_dataset_name, scannumber = dict_scan['sample_dataset_scanindex'].rsplit('_', 1)
    dict_scan['nodeinhdf5file'] = dict_scan['samplename'].decode('UTF-8')+f'/{concat_sample_dataset_name}/{scannumber}.1'
    if CCDLabel in  ('EIGER_4MCdTe',):
        dict_scan['prefix'] = 'eiger4m_'
        dict_scan['suffix'] = 'h5'
    else:
        dict_scan['suffix'] = 'tif' 
        dict_scan['prefix'] = 'img_'
    dict_scan['listindices'] = np.arange(0,mapdimensions[0]*mapdimensions[1])
    dict_scan['nbimagesperline'] = mapdimensions[0]
    dict_scan['mapdimensions'] = mapdimensions
    dict_scan['peaklistfile'] = None
    dict_scan['fastaxis'] = dict_command['fastmotor']
    dict_scan['slowaxis'] = dict_command.get('slowmotor', None)
    dict_scan['collector'] = 'pixelval'
    dict_scan['CCDLabel'] = CCDLabel

    GT.printgreen(f'scan dictionary created for key {item_idx} :) ')
    
    return dict_scan


def get_unique_node_prefixes(hdf5_path, delimiter: str = "_"):
    """
    Retrieve the list of unique prefixes from node names in an HDF5 file.

    Args:
        hdf5_path (str): Path to the HDF5 file.
        delimiter (str): Delimiter used to split node names (default: "_").

    Returns:
        list: Unique prefixes of node names.
    """
    with h5py.File(hdf5_path, 'r', locking=False) as f:
        prefixes = set()
        for name in f.keys():
            # Split the node name by the delimiter and take the first part as the prefix
            prefix = name.split(delimiter)[0]
            prefixes.add(prefix)
        return sorted(prefixes)  # Return sorted list for readability
        

def get_scans_cts(pathHDF5, potential_motors=('xech','yech','zech','hfoc','zf','xtech','ytech', 'thf','xps','yps', 'sx','sy'),
                            potential_scantypes=('ascan','amesh','loopscan','a2scan', 'fscan2d', 'fscan','loopscan'),
                            n_last:int=1000,
                            node_prefix:str=None,
                            node_substrings: list = None,
                            substrings_logic: str = "OR",
                            only_endreason_SUCCESS=False,
                            exclude_substrings: list = None,
                            verbose:int=0, node_filter=None):

    """table of the scans of a BLISS hdf5 file (n_last ones, filtered by node names, types and end reason) with
    their motors and counters"""
    res = getall_from_hdf5file(pathHDF5, n_last=n_last,
                                    node_prefix=node_prefix,
                                    node_substrings=node_substrings,
                                    substrings_logic=substrings_logic,
                                    exclude_substrings=exclude_substrings,
                                    verbose=verbose-1, node_filter=node_filter)   # scans and ct

    listscans = []
    listcts = []
    if len(res)==0:
        GT.printyellow(f'Any node fullfills the conditions:\nnode_prefix={node_prefix}\nnode_substrings={node_substrings}')
        GT.printyellow(f'Try to be less restrictive !!')
        return [],[]
    for elem in res[0]:
        #print('elem',elem)
        kkey,scanindex,jj,ddate,edate, longcommand, localhdf5file, endreason, samplename = elem
        if only_endreason_SUCCESS and endreason not in ('SUCCESS',):
            continue
        fullcommand = longcommand.split(kkey)[-1].strip()
        scantype = fullcommand.split(' ')[0]
        #print(scantype)
        if jj != '1':
            print(elem)
        strmotors = ''
        foundmotors=False
        for pm in potential_motors:
            if pm in fullcommand:
                strmotors+=' '+pm
                foundmotors = True
        if len(strmotors)>1:
            motors = strmotors[1:]
        else:
            motors = ''

        #imagefolder = os.path.join(pathHDF5.split('/RAW_DATA/')[1].rsplit('/',1)[0],'scan%04d'%int(scanindex))
        imagefolder = os.path.join(os.path.split(localhdf5file)[0], 'scan%04d'%int(scanindex))
        if scantype in ('ct'):
            listcts.append([ddate,edate, kkey,fullcommand,scanindex,scantype, motors, localhdf5file, imagefolder, endreason, samplename])

        if not foundmotors:
            continue
        if scantype in potential_scantypes:
            listscans.append([ddate,edate, kkey,fullcommand,scanindex,scantype, motors, localhdf5file, imagefolder, endreason, samplename])

    return listscans, listcts
    

def ReadHdf5_v2(fname, scan, outputdate=False):
    """extract data of a scan in a ESRF Bliss made hdf5 file

    NOT USED?

    :param fname: file object or string (path)
    :type fname: file object or string
    :param scan: scan index
    :type scan: integer
    :param outputdate: output starting date of the scan in ascii format, defaults to False
    :type outputdate: bool, optional
    """
    # os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    with h5py.File(fname, 'r', locking=False) as f:

        i_scan = '%d' % scan + '.1'
        print('i_scan', i_scan)
        print('fname', f)
        print('fname[i_scan]', f[i_scan])
        datasetnames = [key for key in f[i_scan]['measurement'].keys()]
        d = {}
        for _n in datasetnames:
            d[_n] = f[i_scan]['measurement'][_n][()]

        if h5py.__version__>='3':
            title = f[i_scan]['title'][()].decode('UTF-8')
            st = f[i_scan]['start_time'][()].decode('UTF-8')
            et = f[i_scan]['end_time'][()].decode('UTF-8')
        else:
            title = f[i_scan]['title'].value
            st = f[i_scan]['start_time'].value
            et = f[i_scan]['end_time'].value
        duration = parsehdf5time(et)[1] - parsehdf5time(st)[1]
        
        print('title', title)
        print('duration', duration)
        
        if not outputdate:
            return title, d
        else:
            return title, d, st

def readdata_from_hdf5key(listkeyprops, key, outputdate=False, verbose=False, usercounterslist=None,
                          userpositionerslist=None):
    """read a lowest level hdf5 file pointing to data corresponding to the key 

    :param listkeyprops: array of strings which lists all the keys (see getmeshscan_from_hdf5file() of plotmeshspecGUI.py). Each element is:
    props=['%s_%s'%(keyfilename,idx),idx, postfix, startdate, '%s_%s %s'%(keyfilename, idx, scancommand), filename]
    :type fname: file object or string
    :param key: scan id  (key in hdf5 file)
    :type key: string
    :param outputdate: output starting date of the scan in ascii format, defaults to False
    :type outputdate: bool, optional
    """
    if usercounterslist is not None:
        counterslist = usercounterslist
    if userpositionerslist is not None:
        positionerslist = userpositionerslist

    if verbose: print('\n ----- In readdata_from_hdf5key()  -----')
    if 0: #verbose:
        print('In readdata_from_hdf5key(), Input parameters :')
        print('listkeyprops',listkeyprops)
        print('listkeyprops',type(listkeyprops))
        print('len listkeyprops',len(listkeyprops))
        print('listkeyprops[0]',listkeyprops[0])
        print('listkeyprops[1]',listkeyprops[1])

    try:
        _ix = np.where(listkeyprops[:,0]==key)[0]
    except:
        _ix = np.where(listkeyprops[0][:,0]==key)[0]

    if 0: #verbose:
        print('key : ',key)
        print('listkeyprops[:,0] :',listkeyprops[:,0])
        print('_ix :',_ix)
        print('listkeyprops[_ix]', listkeyprops[_ix])

    if len(_ix)==0:
        title ='Not Reachable'
        d={}
        st =''
        print('key Not Reachable')
    else:
        assert len(_ix)==1
        print('listkeyprops[_ix[0]]', listkeyprops[_ix[0]])
        general_id, idx, postfix, startdate, endtime, commandtitle, fullpath, endreason, samplename = listkeyprops[_ix[0]]
        
        #os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
        with h5py.File(fullpath, 'r', locking=False) as f:

            i_scan = '%s.%s'%(idx, postfix)
            # print('i_scan', i_scan)
            # print('fname', f)
            # print('fname[i_scan]', f[i_scan])
            datasetnames = [key for key in f[i_scan]['measurement'].keys() if key not in FORBIDDENCOUNTERS]
            d = {}
            if verbose:
                print('datasetnames', datasetnames)
            for _n in datasetnames:
                d[_n] = f[i_scan]['measurement'][_n][()]
                if _n =='mpxcdte':
                    print('type', type(f[i_scan]['measurement'][_n]))
                    d[_n] = f[i_scan]['measurement'][_n][:]
            
            if h5py.__version__>='3':
                title = f[i_scan]['title'][()].decode('UTF-8')
                st = f[i_scan]['start_time'][()].decode('UTF-8')
                et = f[i_scan]['end_time'][()].decode('UTF-8')
            else:
                title = f[i_scan]['title'].value
                st = f[i_scan]['start_time'].value
                et = f[i_scan]['end_time'].value
            duration = parsehdf5time(et)[1] - parsehdf5time(st)[1]

            positionersnames = [key for key in f[i_scan]['instrument']['positioners'].keys()]
            posmotors={}

            if verbose:
                print('positionersnames', positionersnames)
            for _n in positionersnames:
                posmotors[_n] = f[i_scan]['instrument']['positioners'][_n][()]
            
            if verbose:
                print('title', title)
                print('duration', duration)
            
        if not outputdate:
            return title, d, posmotors, fullpath
        else:
            return title, d, posmotors, fullpath, st


def ReadHdf5(fname, scan, outputdate=False):
    """extract data of a scan in a ESRF Bliss made hdf5 file when key are formatted as int.1

    :param fname: file object or string (path)
    :type fname: file object or string
    :param scan: string for scan id  (key in hdf5 file)
    :type scan: integer
    :param outputdate: output starting date of the scan in ascii format, defaults to False
    :type outputdate: bool, optional
    """
    #os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    with h5py.File(fname, 'r', locking=False) as f:

        i_scan = '%d' % scan + '.1'
        print('i_scan', i_scan)
        print('fname', f)
        print('fname[i_scan]', f[i_scan])
        datasetnames = [key for key in f[i_scan]['measurement'].keys()]
        d = {}
        for _n in datasetnames:
            d[_n] = f[i_scan]['measurement'][_n][()]

        if h5py.__version__>='3':
            title = f[i_scan]['title'][()].decode('UTF-8')
            st = f[i_scan]['start_time'][()].decode('UTF-8')
            et = f[i_scan]['end_time'][()].decode('UTF-8')
        else:
            title = f[i_scan]['title'].value
            st = f[i_scan]['start_time'].value
            et = f[i_scan]['end_time'].value
        duration = parsehdf5time(et)[1] - parsehdf5time(st)[1]
        
        print('title', title)
        print('duration', duration)
        
        if not outputdate:
            return title, d
        else:
            return title, d, st


# methods of future class  scan (see DAXM)
def getpeaklist(dictparam:dict, data:np.ndarray=None, filepath:str=None):
    """set item peaklist (2D array) of dictparam"""
    if data is not None:
        assert len(data.shape)==2
        dictparam['peaklistfile'] = None
        dictparam['peaklist'] = data
        print("key 'peaklist' is filled")
        return
    
    if filepath is not None:
        dictparam['peaklistfile'] = filepath
    
    if dictparam['peaklistfile'].endswith('dat'):
        # read file in dict.peaklistfile
        data=IOLT.read_Peaklist(dictparam['peaklistfile'])[:,:2]
    else:
        XY = IOLT.readfile_cor(dictparam['peaklistfile'])[3:5]
        data =np.array(XY).T
    
    print('getpeaklist data', data)    
            
    dictparam['peaklist'] = data
    print(" read 'peaklistfile' and set 'peaklist'")




def sortpeaklist(dictparam):
    """sort peaklist by increasing y ---for multiprocessing purpose (pixel values)------"""
    dictparam['peaklist'] = GT.sortpeaklist_by_y(dictparam['peaklist'])
    print('peaks are sorted by Y position')

def setnumberimagesperline(dictparam, nbimagesperline=None):
    """ set dictparam['nbimagesperline'] """
    if nbimagesperline is not None:
        assert isinstance(nbimagesperline, int)
        dictparam['nbimagesperline']=nbimagesperline
    elif 'mapdimensions' in dictparam:
        mapdim=dictparam['mapdimensions']
        if len(mapdim)==2:
            dictparam['nbimagesperline']=mapdim[1]
        else:
            dictparam['nbimagesperline']=mapdim[0]


