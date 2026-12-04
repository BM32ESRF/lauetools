r"""
GUI module to refine orientation and strain from Laue spots lists

Main author is J. S. Micha:   micha [at] esrf [dot] fr

version Aug 2019
from LaueTools package hosted in

https://gitlab.esrf.fr/micha/lauetools
"""

import time
import os
import threading
import wx
import wx.lib.mixins.listctrl as listmix
import numpy as np

if wx.__version__ < "4.":
    WXPYTHON4 = False
else:
    WXPYTHON4 = True
    wx.OPEN = wx.FD_OPEN
    wx.CHANGE_DIR = wx.FD_CHANGE_DIR

    def sttip(argself, strtip):
        """alias for wxpython4
        """
        return wx.Window.SetToolTip(argself, wx.ToolTip(strtip))

    wx.Window.SetToolTipString = sttip


from .. import lauecore as LT
from .. import CrystalParameters as CP
from .. import indexingSpotsSet as ISS
from .. import indexingAnglesLUT as INDEX
from .. import IOLaueTools as IOLT
from .. import generaltools as GT
from .. import dict_LaueTools as DictLT
from . MaterialsEditor import MaterialComboBox
from .. import spotsproposal as SPROP
from . PlotRefineGUI import Plot_RefineFrame
from . ResultsIndexationGUI import RecognitionResultCheckBox
from . import OpenSpotsListFileGUI as OSLFGUI



# --- ----------------   Classical Indexation Board
class DistanceScreeningIndexationBoard(wx.Frame):
    """
    Class of GUI for the automatic indexation board of
    a single peak list with a single material or structure

    called also by autoindexation
    """
    SPREAD_MINSEP = {'angle': 5., 'pixel': 150.}   # default minimum separation of the 'spread' option

    def __init__(self, parent, _id, indexation_parameters, title,
                                        StorageDict=None, DataSetObject=None):

        wx.Frame.__init__(self, parent, _id, title, size=(1000, 850))

        if parent is not None:
            self.parent = parent
            self.mainframe = self.parent
        else:
            self.mainframe = self

        self.kf_direction = indexation_parameters["kf_direction"]
        self.DataPlot_filename = indexation_parameters["DataPlot_filename"]
        self.key_material = None
        self.dict_Materials = indexation_parameters["dict_Materials"]
        self.dict_Rot = indexation_parameters["dict_Rot"]
        self.list_of_cliques = indexation_parameters["Cliques"]

        self.current_exp_spot_index_list = indexation_parameters["DataToIndex"]["current_exp_spot_index_list"]
        #         print "self.current_exp_spot_index_list", self.current_exp_spot_index_list
        self.data_theta = indexation_parameters["DataToIndex"]["data_theta"]
        self.data_chi = indexation_parameters["DataToIndex"]["data_chi"]
        self.data_I = indexation_parameters["DataToIndex"]["data_I"]
        self.dataXY_exp = indexation_parameters["DataToIndex"]["dataXY"]

        self.ClassicalIndexation_Tabledist = indexation_parameters["DataToIndex"]["ClassicalIndexation_Tabledist"]

        self.defaultParam = indexation_parameters["detectorparameters"]
        self.detectordiameter = indexation_parameters["detectordiameter"]
        self.pixelsize = indexation_parameters["pixelsize"]
        self.framedim = indexation_parameters["dim"]

        self.CCDLabel = indexation_parameters["CCDLabel"]

        self.datatype = "2thetachi"

        self.CCDdetectorparameters = {}
        self.CCDdetectorparameters["CCDcalib"] = indexation_parameters["detectorparameters"]
        self.CCDdetectorparameters["framedim"] = indexation_parameters["dim"]
        self.CCDdetectorparameters["pixelsize"] = indexation_parameters["pixelsize"]
        self.CCDdetectorparameters["CCDLabel"] = indexation_parameters["CCDLabel"]
        self.CCDdetectorparameters["detectorparameters"] = indexation_parameters["detectorparameters"]
        self.CCDdetectorparameters["detectordiameter"] = indexation_parameters["detectordiameter"]

        self.IndexationParameters = indexation_parameters
        
        self.IndexationParameters["Filename"] = indexation_parameters["DataPlot_filename"]
        self.dirname = indexation_parameters["dirname"]
        self.IndexationParameters["DataPlot_filename"] = indexation_parameters["DataPlot_filename"]
        self.IndexationParameters["current_processedgrain"] = indexation_parameters["current_processedgrain"]
        self.IndexationParameters["mainAppframe"] = indexation_parameters["mainAppframe"]
        self.IndexationParameters["indexationframe"] = self

        # print("keys of self.IndexationParameters in DistanceScreeningIndexationBoard",
        #                                     list(self.IndexationParameters.keys()))

        if self.CCDLabel in ("MARCCD165", "ROPER159", "VHR_PSI"):
            self.IndexationParameters["flipyaxis"] = True
        else:
            self.IndexationParameters["flipyaxis"] = False

        if StorageDict is None:
            self.StorageDict = {}
            self.StorageDict["mat_store_ind"] = self.mainframe.mat_store_ind
            self.StorageDict["Matrix_Store"] = self.mainframe.Matrix_Store
            self.StorageDict["dict_Rot"] = self.mainframe.dict_Rot
        else:
            self.StorageDict = StorageDict

        self.DataSet = DataSetObject

        self.list_materials = []
        self.combokeymaterial = None
        self.spotsorder = None
        self.dict_param, self.dict_param_list = None, None
        self.select_chi, self.select_theta = None, None
        self.select_dataX, self.select_dataY, self.select_I = None, None, None
        self.data = None
        self.select_dataXY = None
        self.bestmatrices = []
        self.TwicethetaChi_solution = None
        self.config_irp_filename = None

        self.initGUI()

    def initGUI(self):
        """
        GUI widgets
        """
        font3 = wx.Font(10, wx.MODERN, wx.NORMAL, wx.BOLD)

        title1 = wx.StaticText(self, -1, "Spots Selection")
        title1.SetFont(font3)
        txtcf = wx.StaticText(self, -1, "Current File:        %s   " % self.DataPlot_filename)
        txtcfolder = wx.StaticText(self, -1, "Folder:        %s   " % self.dirname)
        nbspots_in_data = len(self.current_exp_spot_index_list)
        mssstxt = wx.StaticText(self, -1, "Spots set Size         ")
        self.nbspotmaxformatching = wx.SpinCtrl(self, -1, str(nbspots_in_data),
                                                        (60, -1), min=3, max=nbspots_in_data)

        self.setAchck = wx.CheckBox(self, -1, "")
        self.setAchck.SetValue(True)
        cstxt = wx.StaticText(self, -1, "Spots set A")
        self.spotlistA = wx.TextCtrl(self, -1, "0", size=(200, -1))
        self.sethklchck = wx.CheckBox(self, -1, "set hkl of set A spots")
        self.sethklcentral = wx.TextCtrl(self, -1, "[1,0,0]")

        self.setBchck = wx.CheckBox(self, -1, "")
        self.setBchck.SetValue(True)
        rsstxt = wx.StaticText(self, -1, "Spots Set B (0 to MAXINDEXPROBED): ")
        self.spotlistB = wx.TextCtrl(self, -1, "to10", (200, -1))

        proptxt = wx.StaticText(self, -1, "Propose spots set A: ")
        self.propzonesbtn = wx.Button(self, -1, "Zones intersects")
        zonestoltxt = wx.StaticText(self, -1, "tol.(deg)")
        self.zonestol = wx.TextCtrl(self, -1, "0.05", size=(55, -1))
        self.proptripletsbtn = wx.Button(self, -1, "Triplets")
        tripletstoltxt = wx.StaticText(self, -1, "tol.(deg)")
        self.tripletstol = wx.TextCtrl(self, -1, "0.03", size=(55, -1))
        self.propmergebtn = wx.Button(self, -1, "Merge")
        nbproptxt = wx.StaticText(self, -1, "nb spots")
        self.nbproposedspots = wx.SpinCtrl(self, -1, "10", (60, -1), min=2, max=100)
        self.spreadchck = wx.CheckBox(self, -1, "spread: min. sep.")
        self.spreadchck.SetValue(False)
        self.spreadminsep = wx.TextCtrl(self, -1, "%g" % self.SPREAD_MINSEP['angle'], size=(50, -1))
        self.spreadmetric = wx.Choice(self, -1, choices=["deg", "pixel"])
        self.spreadmetric.SetSelection(0)
        self.spreadmetric.Bind(wx.EVT_CHOICE, self.OnSpreadMetric)
        self.propneighboursbtn = wx.Button(self, -1, "Neighbourhoods")
        self.propintensebtn = wx.Button(self, -1, "Intense + neighbourhoods")
        self.propmlbtn = wx.Button(self, -1, "HKL classifier (ML)")
        self.mlmodelbtn = wx.Button(self, -1, "model...", size=(70, -1))
        self.mlquerybtn = wx.Button(self, -1, "HKL query...")
        self.plotproposedchck = wx.CheckBox(self, -1, "plot proposed spots")
        self.plotproposedchck.SetValue(False)
        self.plotproposedchck.Bind(wx.EVT_CHECKBOX, self.OnPlotProposedSpots)
        self.mlmodelfile = None
        self.mlmodel_auto = False     # True: model picked automatically from the library for the material
        self.propmlbtn.Bind(wx.EVT_BUTTON, self.OnProposeSpotsML)
        self.mlquerybtn.Bind(wx.EVT_BUTTON, self.OnQueryHKLClassifier)
        # buttons which may provide the spots set A: the last used one is highlighted
        self.setA_buttons = {'zones': self.propzonesbtn, 'triplets': self.proptripletsbtn,
                             'merge': self.propmergebtn, 'neighbours': self.propneighboursbtn,
                             'intense+neighbours': self.propintensebtn, 'ml': self.propmlbtn, 'mlquery': self.mlquerybtn}
        self.setA_source = None
        self._writing_spotsA = False
        self.spotlistA.Bind(wx.EVT_TEXT, self.OnEditSpotsSetA)
        self.mlmodelbtn.Bind(wx.EVT_BUTTON, self.OnChooseMLModel)
        self.propzonesbtn.Bind(wx.EVT_BUTTON, self.OnProposeSpotsZones)
        self.proptripletsbtn.Bind(wx.EVT_BUTTON, self.OnProposeSpotsTriplets)
        self.propmergebtn.Bind(wx.EVT_BUTTON, self.OnProposeSpotsMerge)
        self.propneighboursbtn.Bind(wx.EVT_BUTTON, self.OnProposeSpotsNeighbours)
        self.propintensebtn.Bind(wx.EVT_BUTTON, self.OnProposeSpotsIntense)

        lutrectxt = wx.StaticText(self, -1, "Angles LUT Recognition")
        lutrectxt.SetFont(font3)

        drtatxt = wx.StaticText(self, -1, "Recognition Tol. Angle(deg)")
        self.DRTA = wx.TextCtrl(self, -1, "0.5")
        luttxt = wx.StaticText(self, -1, "LUT Nmax")
        self.nLUT = wx.SpinCtrl(self, -1, "4", (50, -1), min=3, max=7)

        elemtxt = wx.StaticText(self, -1, "Materials")
        self.SetMaterialsCombo(0)
        self.refresh = wx.Button(self, -1, "Refresh")
        self.refresh.Bind(wx.EVT_BUTTON, self.SetMaterialsCombo)
        #self.applyrulesLUT = wx.CheckBox(self, -1, "Apply Extinc. Rules")
        self.applyrulesLUT = wx.CheckBox(self, -1, "Apply Extinc. Rules")
        self.applyrulesLUT.SetValue(True)

        matchtxt = wx.StaticText(self, -1, "Matching")
        matchtxt.SetFont(font3)

        mtatxt = wx.StaticText(self, -1, "Matching Tol. Angle(deg)")
        self.MTA = wx.TextCtrl(self, -1, "0.2")
        resangtxt = wx.StaticText(self, -1, "Min. d-spacing")
        self.ResolutionAngstromctrl = wx.TextCtrl(self, -1, "False", (70, -1))

        emaxtxt = wx.StaticText(self, -1, "Energy max.: ")
        self.emax = wx.SpinCtrl(self, -1, "22", (60, -1), min=10, max=150)
        mnmstxt = wx.StaticText(self, -1, "Matching Threshold")
        self.MNMS = wx.SpinCtrl(self, -1, "15", (60, -1), min=1, max=500)

        pptxt = wx.StaticText(self, -1, "Filtering && Post Processing")
        pptxt.SetFont(font3)

        self.filterMatrix = wx.CheckBox(self, -1,
                                        "Remove equivalent Matrices (cubic symmetry)")
        self.filterMatrix.SetValue(True)
        self.verbosetxt = wx.StaticText(self, -1, "verbose level")
        self.verboselevel = wx.SpinCtrl(self, -1, "0",(60, -1), min=0, max=10)
        

        self.showplotBox = wx.CheckBox(self, -1, "Plot Best result")
        self.showplotBox.SetValue(False)

        self.indexation_index = 0
        self.writestatsfile = wx.CheckBox(self, -1, "Write stats file")
        self.indexingstats_filename = (f'indexingresults_beforefiltering_{self.indexation_index}.txt')
        self.indexingstatstctrl = wx.TextCtrl(self, -1, "%s" % self.indexingstats_filename)
        self.writestatsfile.SetValue(False)

        
        self.config_irp_filename = (self.DataPlot_filename[: -4] + "_%d.irp" % self.indexation_index)
        spcftxt= wx.StaticText(self, -1, "Saving parameters in config file")
        self.output_irp = wx.TextCtrl(self, -1, "%s" % self.config_irp_filename,
                                     size=(250, -1))

        self.StartButton = wx.Button(self, -1, "Start", size=(-1, 80))
        self.StartButton.SetFont(font3)
        self.StopButton = wx.Button(self, -1, "Stop", size=(-1, 80))
        self.StopButton.SetToolTipString('Stop the running indexation safely: the processes of the matching rates are '
                                         'terminated and the solutions found so far are kept')
        self.StopButton.Disable()
        self._running, self._quit_after_stop = False, False
        quitbtn = wx.Button(self, 2, "Quit", size=(-1, 80))
        self.textprocess = wx.StaticText(self, -1, "                     ")
        self.gauge = wx.Gauge(self, -1, 1000, size=(250, -1))

        self.StartButton.Bind(wx.EVT_BUTTON, self.OnStart)
        self.StopButton.Bind(wx.EVT_BUTTON, self.OnStop)
        quitbtn.Bind(wx.EVT_BUTTON, self.OnQuit)

        self.sb = self.CreateStatusBar()

        #-----  use input of cliques
        if self.list_of_cliques is not None:
            cliqueindex = 0
            self.spotlistA.SetValue(str(self.list_of_cliques[cliqueindex].tolist()))
            self.setBchck.SetValue(False)

        # layout
        h1box = wx.BoxSizer(wx.HORIZONTAL)
        h1box.Add(mssstxt, 0, wx.EXPAND, 10)
        h1box.Add(self.nbspotmaxformatching, 0, wx.EXPAND, 10)

        h2box = wx.BoxSizer(wx.HORIZONTAL)
        h2box.Add(self.setAchck, 0, wx.EXPAND|wx.ALL, 10)
        h2box.Add(cstxt, 0, wx.EXPAND|wx.ALL, 10)
        h2box.Add(self.spotlistA, 0, wx.EXPAND|wx.ALL, 10)
        h2box.Add(self.sethklchck, 0, wx.EXPAND|wx.ALL, 10)
        h2box.Add(self.sethklcentral, 0, wx.EXPAND|wx.ALL, 10)

        h3box = wx.BoxSizer(wx.HORIZONTAL)
        h3box.Add(self.setBchck, 0, wx.EXPAND|wx.ALL, 10)
        h3box.Add(rsstxt, 0, wx.EXPAND|wx.ALL, 10)
        h3box.Add(self.spotlistB, 0, wx.EXPAND|wx.ALL, 10)

        h3bisbox = wx.BoxSizer(wx.HORIZONTAL)
        h3bisbox.Add(proptxt, 0, wx.EXPAND|wx.ALL, 10)
        h3bisbox.Add(self.propzonesbtn, 0, wx.EXPAND|wx.ALL, 5)
        h3bisbox.Add(zonestoltxt, 0, wx.EXPAND|wx.TOP|wx.BOTTOM, 10)
        h3bisbox.Add(self.zonestol, 0, wx.EXPAND|wx.ALL, 5)
        h3bisbox.AddSpacer(10)
        h3bisbox.Add(self.proptripletsbtn, 0, wx.EXPAND|wx.ALL, 5)
        h3bisbox.Add(tripletstoltxt, 0, wx.EXPAND|wx.TOP|wx.BOTTOM, 10)
        h3bisbox.Add(self.tripletstol, 0, wx.EXPAND|wx.ALL, 5)
        h3bisbox.AddSpacer(10)
        h3bisbox.Add(self.propmergebtn, 0, wx.EXPAND|wx.ALL, 5)
        h3bisbox.Add(nbproptxt, 0, wx.EXPAND|wx.ALL, 10)
        h3bisbox.Add(self.nbproposedspots, 0, wx.EXPAND|wx.ALL, 5)
        h3bisbox.AddSpacer(10)
        h3bisbox.Add(self.spreadchck, 0, wx.EXPAND|wx.ALL, 10)
        h3bisbox.Add(self.spreadminsep, 0, wx.EXPAND|wx.ALL, 5)
        h3bisbox.Add(self.spreadmetric, 0, wx.EXPAND|wx.ALL, 5)

        h3neighbox = wx.BoxSizer(wx.HORIZONTAL)
        h3neighbox.Add(wx.StaticText(self, -1, "Propose spots set A (zone lines and neighbourhood): "), 0,
                       wx.EXPAND|wx.ALL, 10)
        h3neighbox.Add(self.propneighboursbtn, 0, wx.EXPAND|wx.ALL, 5)
        h3neighbox.Add(self.propintensebtn, 0, wx.EXPAND|wx.ALL, 5)

        h3terbox = wx.BoxSizer(wx.HORIZONTAL)
        h3terbox.Add(wx.StaticText(self, -1, "Propose spots set A (hkl classifier, ML): "), 0, wx.EXPAND|wx.ALL, 10)
        h3terbox.Add(self.propmlbtn, 0, wx.EXPAND|wx.ALL, 5)
        h3terbox.Add(self.mlmodelbtn, 0, wx.EXPAND|wx.ALL, 5)
        h3terbox.Add(self.mlquerybtn, 0, wx.EXPAND|wx.ALL, 5)
        h3terbox.AddSpacer(20)
        h3terbox.Add(self.plotproposedchck, 0, wx.EXPAND|wx.ALL, 10)

        h4box = wx.BoxSizer(wx.HORIZONTAL)
        h4box.Add(drtatxt, 0, wx.EXPAND|wx.ALL, 10)
        h4box.Add(self.DRTA, 0, wx.EXPAND|wx.ALL, 10)
        h4box.Add(luttxt, 0, wx.EXPAND|wx.ALL, 10)
        h4box.Add(self.nLUT, 0, wx.EXPAND|wx.ALL, 10)

        h5box = wx.BoxSizer(wx.HORIZONTAL)
        h5box.Add(elemtxt, 0, wx.EXPAND|wx.ALL, 10)
        h5box.Add(self.combokeymaterial, 0, wx.EXPAND|wx.ALL, 10)
        h5box.Add(self.refresh, 0, wx.EXPAND|wx.ALL, 10)
        h5box.Add(self.applyrulesLUT, 0, wx.EXPAND|wx.ALL, 10)

        h6box = wx.BoxSizer(wx.HORIZONTAL)
        h6box.Add(mtatxt, 0, wx.EXPAND|wx.ALL, 10)
        h6box.Add(self.MTA, 0, wx.EXPAND|wx.ALL, 10)
        h6box.Add(emaxtxt, 0, wx.EXPAND|wx.ALL, 10)
        h6box.Add(self.emax, 0, wx.EXPAND|wx.ALL, 10)

        h7box = wx.BoxSizer(wx.HORIZONTAL)
        h7box.Add(resangtxt, 0, wx.EXPAND|wx.ALL, 10)
        h7box.Add(self.ResolutionAngstromctrl, 0, wx.EXPAND|wx.ALL, 10)
        h7box.Add(mnmstxt, 0, wx.EXPAND|wx.ALL, 10)
        h7box.Add(self.MNMS, 0, wx.EXPAND|wx.ALL, 10)

        h8box = wx.BoxSizer(wx.HORIZONTAL)
        h8box.Add(self.filterMatrix, 0, wx.EXPAND|wx.ALL, 10)
        h8box.Add(self.verbosetxt, 0, wx.EXPAND|wx.ALL, 10)
        h8box.Add(self.verboselevel, 0, wx.EXPAND|wx.ALL, 10)

        h8bisbox = wx.BoxSizer(wx.HORIZONTAL)
        h8bisbox.Add(self.showplotBox, 0, wx.EXPAND, 10)
        h8bisbox.Add(self.writestatsfile, 0, wx.EXPAND, 10)
        h8bisbox.Add(self.indexingstatstctrl, 0, wx.EXPAND, 10)

        h9box = wx.BoxSizer(wx.HORIZONTAL)
        h9box.Add(spcftxt, 0, wx.EXPAND, 10)
        h9box.Add(self.output_irp, 0, wx.EXPAND, 10)

        h10box = wx.BoxSizer(wx.HORIZONTAL)
        h10box.Add(self.StartButton, 1, wx.EXPAND, 10)
        h10box.Add(self.StopButton, 0, wx.EXPAND, 10)
        h10box.Add(quitbtn, 0, wx.EXPAND, 10)
        h10box.Add(self.textprocess, 0, wx.EXPAND, 10)
        h10box.Add(self.gauge, 0, wx.EXPAND, 10)

        vbox = wx.BoxSizer(wx.VERTICAL)
        vbox.Add(txtcf, 0, wx.EXPAND, 5)
        vbox.Add(txtcfolder, 0, wx.EXPAND, 5)
        vbox.Add(h1box, 0, wx.EXPAND, 5)
        vbox.AddSpacer(5)
        vbox.Add(title1, 0, wx.EXPAND, 5)
        vbox.Add(h2box, 0, wx.EXPAND, 5)
        vbox.Add(h3box, 0, wx.EXPAND, 5)
        vbox.Add(h3bisbox, 0, wx.EXPAND, 5)
        vbox.Add(h3neighbox, 0, wx.EXPAND, 5)
        vbox.Add(h3terbox, 0, wx.EXPAND, 5)
        vbox.AddSpacer(5)
        vbox.Add(lutrectxt, 0, wx.EXPAND, 5)
        vbox.Add(h4box, 0, wx.EXPAND, 5)
        vbox.Add(h5box, 0, wx.EXPAND, 5)
        vbox.AddSpacer(5)
        vbox.Add(matchtxt, 0, wx.EXPAND, 5)
        vbox.Add(h6box, 0, wx.EXPAND, 5)
        vbox.Add(h7box, 0, wx.EXPAND, 5)
        vbox.AddSpacer(5)
        vbox.Add(pptxt, 0, wx.EXPAND, 5)
        vbox.Add(h8box, 0, wx.EXPAND, 5)
        vbox.Add(h8bisbox, 0, wx.EXPAND, 5)
        vbox.Add(h9box, 0, wx.EXPAND, 5)
        vbox.Add(h10box, 0, wx.EXPAND, 5)

        self.SetSizer(vbox)

        self.Show(True)
        self.Centre()

        # tooltips
        emaxtp = "Maximum energy of the white beam bandpass in keV. The higher this number the larger the number of simulated spots"
        emaxtxt.SetToolTipString(emaxtp)
        self.emax.SetToolTipString(emaxtp)

        resangtp = "Raw crystal lattice spacing resolution in Angstrom. HKL spots with lattice spacing smaller than this value are not simulated.\n"
        resangtp += "When crystal disorder occurs spots with low lattice spacings (or large hkl's) are weaks"
        resangtxt.SetToolTipString(resangtp)
        self.ResolutionAngstromctrl.SetToolTipString(resangtp)

        elemtip = "Select reference structure from the Material or Element list."
        self.combokeymaterial.SetToolTipString(elemtip)
        elemtxt.SetToolTipString(elemtip)

        self.refresh.SetToolTipString(
            "Refresh the Material list to admit new materials built in other LaueToolsGUI menus.")

        luttip = "Choose the largest hkl index to build the reference angular distance Looking up Table (LUT). Given n, the LUT contains all mutual angles between normals of lattice planes from (0,0,1) to (n,n,n-1) types"
        luttxt.SetToolTipString(luttip)
        self.nLUT.SetToolTipString(luttip)

        tsstip = ('If checked, set of spot indices to compute all mutual angles between spots of setA and setB: '
                  '"to12" means spot indices 0 to 12 (included), i.e. MAXINDEXPROBED = 12 (written in .irp file); '
                  'or a list [0,3,5,12], a range "5to20" (5 to 20 included), or a single index 5. '
                  'CAUTION! Largest indices of A and B must fullfil max(A) <= max(B) = MAXINDEXPROBED')
        rsstxt.SetToolTipString(tsstip)
        self.spotlistB.SetToolTipString(tsstip)

        mssstip = "Number of experimental spots used find the best matching with the Laue Pattern simulated according to a recognised angle in LUT."
        mssstxt.SetToolTipString(mssstip)
        self.nbspotmaxformatching.SetToolTipString(mssstip)

        cstip = 'Experimental spot index (integer), list of spot indices to be considered as central spots, OR for example "to12" meaning spot indices ranging from 0 to 12 (included), or "80to90" (80 to 90 included). All mutual angles between spots of setA will be considered for recognition. If setB is checked, all mutual angles between spots of setA and spots of setB will be calculated and compared to angles in reference LUT for recognition. CAUTION! Largest indices of A and B must fullfil max(A) <= max(B) = MAXINDEXPROBED'
        # cstip += 'List of spots must written in with bracket (e.g. [0,1,2,5,8]). Central spots index must be strictly lower to nb of spots of the "recognition set".'
        cstxt.SetToolTipString(cstip)
        self.spotlistA.SetToolTipString(cstip)

        propzonestip = ('Fill spots set A with the spots lying at the intersections of the largest number of zone axes '
                        '(lines of aligned spots in the gnomonic projection). These spots are likely to have low Miller '
                        'indices. No material nor lattice parameter is used.')
        self.propzonesbtn.SetToolTipString(propzonestip)
        proptripletstip = ('Fill spots set A with the spots belonging to the largest number of recognised triplets of '
                        'spots: 3 spots whose 3 mutual angles are those of 3 directions with Miller indices up to 2 '
                        'of the selected material. Lattice parameters of the material must be accurate.')
        self.proptripletsbtn.SetToolTipString(proptripletstip)
        proptxt.SetToolTipString('Proposed spots are written in spots set A in increasing order, and spots set B is '
                        'unchecked: angles between all pairs of proposed spots are then used for the recognition.')
        self.propmergebtn.SetToolTipString('Fill spots set A with the spots proposed by both methods '
                        '(Zones intersects and Triplets), each computed with its own tolerance if not done yet.')
        self.propneighboursbtn.SetToolTipString('Fill spots set A with the spots likely to have low Miller indices from '
                        'the zone lines through them and the empty neighbourhood (5 deg) around them, as ranked by a '
                        'small neural network. No material nor lattice parameter is used. Reflection geometry (Z>0) only. '
                        'Weak alone on very crowded patterns of many grains.')
        self.propintensebtn.SetToolTipString('Fill spots set A with the "nb spots" most intense spots and the "nb spots" '
                        'spots proposed by Neighbourhoods.')
        self.propmlbtn.SetToolTipString('Fill spots set A with the spots whose hkl class is recognised with the '
                        'highest confidence (softmax score >= 0.4, |h|+|k|+|l| <= 10) by a neural network classifying '
                        'the gnomonic neighbourhood of each spot (LaueTools.hklclassifier, needs pytorch), '
                        'and whose hkl is in the angular LUT (LUT Nmax = 3 or 4). '
                        'The model must be trained for the material and the detector geometry (calibration). '
                        'All spots of the pattern are used as neighbours; only not yet indexed spots among the '
                        '"Spots set Size" first ones are proposed. Energy max. is used.')
        self.mlquerybtn.SetToolTipString('Open a window listing the hkl class recognised by the hkl classifier (ML) '
                        'for a given number of the first not yet indexed spots, with softmax scores (table sortable '
                        'by clicking on the column headers). Selected spots can be written in spots set A.')
        self.plotproposedchck.SetToolTipString('Plot the Laue pattern (experimental spots in blue, already indexed '
                        'ones in grey) in the detector frame and in the gnomonic projection, with the spots proposed '
                        'for spots set A (red circles: index in spots set A, + hkl recognised by the hkl classifier) '
                        'by Zones intersects, Triplets, Merge, HKL classifier (ML) or HKL query. Checking it plots '
                        'the current spots set A.')
        self.mlmodelbtn.SetToolTipString('Library of the trained hkl classifier models: choose a model, or train a '
                        'new one for the selected material and the detector geometry (calibration) of the data. '
                        'Models are saved in ~/.lauetools/hklclassifier_models (or LAUETOOLS_HKLCLASSIFIER_MODELS_DIR) '
                        'and loaded automatically when the material and the geometry match.')
        nbproptip = 'Number of spots proposed by each method'
        spreadtip = ('Favour proposed spots far apart from each other, keeping the priority to the best ones: the '
                     'candidates are taken in the order of their score (nb of zone axes, nb of triplets, softmax '
                     'score), and a candidate closer than "min. sep." to an already chosen spot is skipped. If '
                     'fewer than "nb spots" are found, the separation is halved for the skipped candidates (and so '
                     'on). Spots set A is written in this order (best first, not sorted by spot index). Distance: '
                     'angle between the scattering vectors (deg), or pixel distance on the detector.')
        self.spreadchck.SetToolTipString(spreadtip)
        self.spreadmetric.SetToolTipString(spreadtip)
        self.spreadminsep.SetToolTipString(spreadtip)
        nbproptxt.SetToolTipString(nbproptip)
        self.nbproposedspots.SetToolTipString(nbproptip)
        zonestoltip = ('Largest angular distance (deg) of a spot to a zone axis. It must be small: 0.03 - 0.08 deg.')
        zonestoltxt.SetToolTipString(zonestoltip)
        self.zonestol.SetToolTipString(zonestoltip)
        tripletstoltip = ('Largest difference (deg) between the angle of 2 spots and the reference angle of 2 directions '
                        'of the material. It must be small: 0.03 - 0.05 deg.')
        tripletstoltxt.SetToolTipString(tripletstoltip)
        self.tripletstol.SetToolTipString(tripletstoltip)

        drtatip = "Tolerance angle (in degree) within which an experimental angle (between a central and a recognition set spot) must be close to a reference angle in LUT to be used for simulation the Laue pattern (to be matched to the experimenal one)."
        drtatxt.SetToolTipString(drtatip)
        self.DRTA.SetToolTipString(drtatip)

        mtatip = "Tolerance angle (in degree) within which an experimental and simulated spots are close enough to be considered as matched."
        mtatxt.SetToolTipString(mtatip)
        self.MTA.SetToolTipString(mtatip)

        mnmstip = "Minimum number of matched spots (experimental with simulated one) to display the matching results of a possible indexation solution."
        mnmstxt.SetToolTipString(mnmstip)
        self.MNMS.SetToolTipString(mnmstip)

        self.showplotBox.SetToolTipString('Plot all exp. and theo. Laue Patterns for which the '
                        'number of matched spots is larger than "Minimum Number Matched spots".')

        self.filterMatrix.SetToolTipString("Keep only one orientation matrix for matrices which "
                                "are equivalent (cubic symmetry unit cell vectors permutations).")

        sethkltip = "Set the [h,k,l] Miller indices of central spot. This will reduce the running time of recognition."
        self.sethklchck.SetToolTipString(sethkltip)
        self.sethklcentral.SetToolTipString(sethkltip)

        self.verboselevel.SetToolTipString("verbose level for details")

        self.applyrulesLUT.SetToolTipString("Apply systematic lattice extinction Rules "
            "when calculating angles LUT from reciprocal directions. "
            "To index single grain high hkl spots, better uncheck this (e.g. back reflection or "
            "transmission geometry.")

    def SetMaterialsCombo(self, _):
        """ set material combo  from   self.dict_Materials
        .. todo:: better to use gridsizer and refresh/update of combo
        """
        #print('In SetMaterialsCombo()')
        #print('self.dict_Materials', self.dict_Materials)

        # materials added in the file by an other program (e.g. lauetools-materials editor)
        DictLT.reload_materials(self.dict_Materials)
        self.list_materials = sorted(self.dict_Materials.keys())

        if self.combokeymaterial is not None:
            # Refresh button: update the list of the existing combo
            self.combokeymaterial.SetItems(self.list_materials)
            if self.combokeymaterial.GetValue() not in self.list_materials:
                self.combokeymaterial.SetValue(self.list_materials[0])
            self.sb.SetStatusText("%d materials" % len(self.list_materials))
            return

        self.combokeymaterial = MaterialComboBox(self, -1, "Ge", (140, 170), size=(150, -1),
                                        choices=self.list_materials)

        # Bind to EVT_COMBOBOX (for dropdown selection)
        self.combokeymaterial.Bind(wx.EVT_COMBOBOX, self.EnterCombokeymaterial)

        # Bind to EVT_TEXT (for typing)
        self.combokeymaterial.Bind(wx.EVT_TEXT, self.OnTypeCombokeymaterial)

        # Optional: Bind to EVT_TEXT_ENTER (for Enter key)
        self.combokeymaterial.Bind(wx.EVT_TEXT_ENTER, self.OnEnterCombokeymaterial)

    # def EnterCombokeymaterial(self, event):
    #     """
    #     in classicalindexation
    #     """
    #     item = event.GetSelection()
    #     self.key_material = self.list_materials[item]
    #     self.filterMatrix.SetValue(CP.hasCubicSymmetry(self.key_material, dictmaterials=self.dict_Materials))

    #     self.sb.SetStatusText("Selected material: %s" % str(self.dict_Materials[self.key_material]))
    #     event.Skip()

    def EnterCombokeymaterial(self, event):
        """
        Handle dropdown selection.
        """
        self.key_material = str(self.combokeymaterial.GetValue())
        self.filterMatrix.SetValue(CP.hasCubicSymmetry(self.key_material, dictmaterials=self.dict_Materials))
        self.sb.SetStatusText("Selected material: %s" % str(self.dict_Materials[self.key_material]))
        event.Skip()

    def OnTypeCombokeymaterial(self, event):
        """
        Handle typing in the ComboBox.
        """
        typed_text = event.GetString()
        if typed_text in self.list_materials:
            self.key_material = typed_text
            self.filterMatrix.SetValue(CP.hasCubicSymmetry(self.key_material, dictmaterials=self.dict_Materials))
            self.sb.SetStatusText("Selected material: %s" % str(self.dict_Materials[self.key_material]))
        else:
            # Optional: Handle invalid input (e.g., show a warning)
            pass
        event.Skip()

    def OnEnterCombokeymaterial(self, event):
        """
        Handle Enter key press (optional).
        """
        typed_text = event.GetString()
        if typed_text in self.list_materials:
            self.key_material = typed_text
            self.filterMatrix.SetValue(CP.hasCubicSymmetry(self.key_material, dictmaterials=self.dict_Materials))
            self.sb.SetStatusText("Selected material: %s" % str(self.dict_Materials[self.key_material]))
        else:
            # Optional: Revert to the last valid selection
            self.combokeymaterial.SetValue(self.key_material)
        event.Skip()

    def getparams_for_irpfile(self):
        """get indexation and refine parameters to be written in a .irp file

        :return: boolean for success
        """

        # first element is omitted
        List_options = ISS.LIST_OPTIONS_INDEXREFINE[1:]
        
        sethklcentral = "None"
        self.spotsorder = "None"
        if self.sethklchck.GetValue():
            sethklcentral = str(self.sethklcentral.GetValue())

        MatchingAngleTol = float(self.MTA.GetValue())

        nbSpotsToIndex = 1000

        List_Ctrls = [self.combokeymaterial, 1, 5.0, self.emax, 100.0,
                        self.DRTA, MatchingAngleTol, self.spotlistB, 6,
                        self.spotlistA, self.ResolutionAngstromctrl, self.nLUT,
                        sethklcentral, True, nbSpotsToIndex,
                        [MatchingAngleTol, MatchingAngleTol / 2.0],
                        self.emax,   # emax MR: this board computes the matching rate up to emax
                        self.spotsorder]

        self.dict_param = {}
        flag = True
        # print("len(List_options)", len(List_options))
        # print("len(List_Ctrls)", len(List_Ctrls))

        for kk, option_key in enumerate(List_options):
            if not isinstance(List_Ctrls[kk], (int, str, list, float, bool)):
                val = str(List_Ctrls[kk].GetValue())
            else:
                val = List_Ctrls[kk]

            self.dict_param[option_key] = val

        self.dict_param_list = [self.dict_param]

        # print("self.dict_param_list", self.dict_param_list)

        return flag

    def Save_irp_configfile(self, outputfile="mytest_irp.irp"):
        """
        save indexation parameters in .irp file
        """
        ISS.saveIndexRefineConfigFile(self.dict_param_list, outputfilename=outputfile)
        self.save_yaml_configfile(outputfile)

    def save_yaml_configfile(self, irpfile):
        """write next to the .irp file the YAML configuration of indexing_batch (same parameters) to index all the
        .cor files of the series of the current file (notebooks, FileSeries board, SLURM jobs)

        :return: path of the YAML file, None if not written (the GUI goes on)
        """
        import re
        try:
            from .. import indexing_batch as IB
            corfile = str(self.DataPlot_filename)
            corfolder = os.path.dirname(corfile) if os.path.isabs(corfile) else str(self.dirname)
            match = re.fullmatch(r"(.*?)(\d+)\.cor", os.path.basename(corfile))
            if match is None:
                print("No YAML configuration written: %s is not a <prefix><index>.cor file" % corfile)
                return None
            prefix, digits = match.group(1), match.group(2)
            yamlfile = os.path.splitext(str(irpfile))[0] + ".yaml"
            changes = {"test_image_index": int(digits)}
            if not self.setBchck.GetValue():
                # spots set B not checked: angles between spots of set A only
                spotsA = self.readspotssetctrl(self.spotlistA)[0]
                changes["spots set B"] = spotsA if isinstance(spotsA, list) else [spotsA]
            IB.config_from_irp(irpfile, yamlfile, corfolder, self.IndexationParameters["writefolder"], prefix,
                               len(digits), overwrite=True, check=False, **changes)
            print("indexing_batch configuration written: %s" % yamlfile)
            return yamlfile
        except Exception as err:   # never stop the indexation of the GUI
            print("No YAML configuration written from %s: %s" % (irpfile, err))
            return None

    def OnProposeSpotsZones(self, _):
        """fill spots set A with spots at the intersections of zone axes"""
        self.setproposedspots(('zones',))

    def OnProposeSpotsTriplets(self, _):
        """fill spots set A with spots belonging to recognised triplets of low indices directions"""
        self.setproposedspots(('triplets',))

    def OnProposeSpotsMerge(self, _):
        """fill spots set A with the spots proposed by both methods (computed if not done yet)"""
        self.setproposedspots(('zones', 'triplets'), recompute=False)

    def OnProposeSpotsNeighbours(self, _):
        """fill spots set A with spots of low indices recognised from zone lines and empty neighbourhood"""
        self.setproposedspots(('neighbours',))

    def OnProposeSpotsIntense(self, _):
        """fill spots set A with the most intense spots and those of OnProposeSpotsNeighbours()"""
        self.setproposedspots(('intense', 'neighbours'))

    def OnChooseMLModel(self, _):
        """open the library of the hkl classifier models (choose, train a new model)"""
        frame = getattr(self, 'mlmodelsframe', None)
        if frame is not None and frame:     # already opened (and not destroyed)
            frame.Raise()
            frame.refresh()
            return
        self.mlmodelsframe = HKLModelsFrame(self)
        self.mlmodelsframe.Show()

    def set_ml_model(self, modelfile, auto=False):
        """use this hkl classifier model (auto: picked from the library for the material and the geometry)"""
        self.mlmodelfile, self.mlmodel_auto = modelfile, auto
        self.sb.SetStatusText("hkl classifier model%s: %s" % (" (auto)" if auto else "", modelfile))
        frame = getattr(self, 'hklqueryframe', None)
        if frame is not None and frame:
            frame.modeltxt.SetLabel("model: %s" % modelfile)

    def ml_material(self):
        """key and dict_Materials entry of the selected material (None if unknown)"""
        key = str(self.combokeymaterial.GetValue())
        return key, self.dict_Materials.get(key)

    def highlight_setA_source(self, source):
        """colorize the button which provided the spots set A (source: key of self.setA_buttons, None: no one)"""
        self.setA_source = source
        for key, btn in self.setA_buttons.items():
            font = btn.GetFont()
            if key == source:
                btn.SetBackgroundColour(wx.Colour(120, 200, 120))
                btn.SetForegroundColour(wx.BLACK)
                font.SetWeight(wx.FONTWEIGHT_BOLD)
            else:
                btn.SetBackgroundColour(wx.NullColour)
                btn.SetForegroundColour(wx.NullColour)
                font.SetWeight(wx.FONTWEIGHT_NORMAL)
            btn.SetFont(font)
            btn.Refresh()

    def set_spots_set_A(self, spots, source, labels=None):
        """write the spots set A (positions in the current spots set), uncheck spots set B,
        highlight the button (source) which provided them, and plot them if 'plot proposed spots' is checked

        :param labels: dict position -> text (e.g. hkl) shown next to the spot in the plot
        """
        self._writing_spotsA = True
        try:
            self.spotlistA.SetValue(str(spots))
        finally:
            self._writing_spotsA = False
        self.setAchck.SetValue(True)
        # angles between all pairs of proposed spots are probed
        self.setBchck.SetValue(False)
        self.highlight_setA_source(source)
        self.setA_labels = labels or {}
        if self.plotproposedchck.GetValue():
            self.plot_proposed_spots(spots, source, self.setA_labels)

    def OnPlotProposedSpots(self, event):
        """checked: plot the current spots set A"""
        if self.plotproposedchck.GetValue():
            spots, nb, _ = self.readspotssetctrl(self.spotlistA)
            spots = [spots] if nb == 1 else list(spots)
            self.plot_proposed_spots(spots, self.setA_source,
                                     getattr(self, 'setA_labels', {}) if self.setA_source else {})
        event.Skip()

    def plot_proposed_spots(self, spots, source, labels=None):
        """plot the pattern and the spots of set A (positions in the current spots set) in a plot window"""
        titles = {'zones': 'Zones intersects', 'triplets': 'Triplets', 'merge': 'Zones intersects + Triplets',
                  'neighbours': 'Neighbourhoods', 'intense+neighbours': 'Intense + neighbourhoods',
                  'ml': 'HKL classifier (ML)', 'mlquery': 'HKL query (selection)', None: 'spots set A'}
        current = np.asarray(self.current_exp_spot_index_list, int)
        spots = [int(k) for k in spots if 0 <= int(k) < len(current)]
        frame = getattr(self, 'proposedplotframe', None)
        if frame is None or not frame:      # not opened or closed by the user
            self.proposedplotframe = frame = ProposedSpotsPlotFrame(self)
        frame.plot(current[spots] if spots else np.zeros(0, int), spots, titles.get(source, str(source)),
                   labels or {})
        frame.Show()
        frame.Raise()

    def OnEditSpotsSetA(self, event):
        """spots set A edited by the user: no button provided it any more"""
        if not self._writing_spotsA and self.setA_source is not None:
            self.highlight_setA_source(None)
        event.Skip()

    def ml_model_ready(self):
        """check pytorch and get the model file of the hkl classifier: the chosen one, else the best trained model
        of the library for the material and the geometry, else LAUETOOLS_HKLCLASSIFIER_MODEL.
        Otherwise open the models library. :return: True if ready"""
        try:
            import torch   # noqa: F401
            from ..hklclassifier.proposal import default_model_file
            from ..hklclassifier import library as MLLIB
        except ImportError as err:
            wx.MessageBox("The hkl classifier needs pytorch (pip install torch, or pip install lauetools[ml]):\n%s"
                          % err, "Error")
            return False
        key, mdef = self.ml_material()
        if self.mlmodelfile is not None and not os.path.isfile(self.mlmodelfile):
            self.mlmodelfile = None
        if self.mlmodelfile is not None and self.mlmodel_auto:   # material or geometry changed since?
            try:
                info = MLLIB.model_info(ptfile=self.mlmodelfile)
                mis = MLLIB.geometry_mismatch(info, self.ml_geometry()['calib'], self.CCDLabel)
                if info.get('material') != key or (mis is not None and not mis['ok']):
                    self.mlmodelfile = None
            except Exception:   # noqa: BLE001
                self.mlmodelfile = None
        if self.mlmodelfile is None:
            try:
                info = MLLIB.find_model(key, self.ml_geometry()['calib'], self.CCDLabel,
                                        mdef[1] if mdef is not None else None)
            except Exception as err:    # noqa: BLE001
                print("hkl classifier library not readable: %s" % err)
                info = None
            if info is not None:
                self.set_ml_model(info['file'], auto=True)
            elif default_model_file() is not None:
                self.set_ml_model(default_model_file())
        if self.mlmodelfile is None:
            self.OnChooseMLModel(None)
            wx.MessageBox("No trained hkl classifier model for %s with this detector geometry.\n"
                          "Choose a model or train a new one in the models window." % key, "INFO")
            return False
        return True

    def ml_geometry(self):
        """detector geometry arguments of the hkl classifier"""
        return dict(calib=[float(v) for v in self.defaultParam[:5]], ccdlabel=self.CCDLabel,
                    pixelsize=float(self.pixelsize), framedim=self.framedim, kf_direction=self.kf_direction)

    def ml_alldata(self):
        """2theta, chi, intensity (None if not known) of ALL the spots (all are neighbours of the query spots)"""
        alldata = self.IndexationParameters["AllDataToIndex"]
        twotheta = 2. * np.asarray(alldata["data_theta"], float)
        chi = np.asarray(alldata["data_chi"], float)
        intensity = np.asarray(alldata["data_I"], float) if "data_I" in alldata else None
        return twotheta, chi, intensity

    def OnQueryHKLClassifier(self, _):
        """open the window of the hkl classes recognised by the hkl classifier for the first spots"""
        if not self.ml_model_ready():
            return
        frame = getattr(self, 'hklqueryframe', None)
        if frame is not None and frame:     # already opened (and not destroyed)
            frame.Raise()
            return
        self.hklqueryframe = HKLClassifierQueryFrame(self)
        self.hklqueryframe.Show()

    def query_hkl_classifier(self, nbspots, top_k=3):
        """hkl classes recognised by the classifier for the nbspots first spots of the current spots set
        (not yet indexed spots). All the spots of the pattern are used as neighbours.

        :return: list of rows (tuples, see HKLClassifierQueryFrame.columns), str info
        """
        from ..hklclassifier.proposal import get_classifier
        twotheta, chi, intensity = self.ml_alldata()
        nbspots = min(int(nbspots), len(self.current_exp_spot_index_list))
        candidates = np.asarray(self.current_exp_spot_index_list[:nbspots], int)
        nlut = int(self.nLUT.GetValue())
        emax = float(self.emax.GetValue())
        t0 = time.perf_counter()
        clf = get_classifier(self.mlmodelfile, **self.ml_geometry())
        tload = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = clf.predict(twotheta, chi, 5., emax, top_k=top_k, n_psi_peaks=1, with_same=False,
                           intensity=intensity)
        dt = time.perf_counter() - t0
        inlut = clf.classes_in_lut(nlut)
        other = clf.families.other
        fmt = lambda h: "%d %d %d" % tuple(h)
        rows = []
        for pos, i in enumerate(candidates):
            queried = bool(pred['queried'][i])
            cls = pred['cls'][i]
            hkl = [fmt(pred['hkl'][i, k]) if (queried and cls[k] != other) else ("other" if queried else "-")
                   for k in range(top_k)]
            sc = [float(pred['p_cls'][i, k]) for k in range(top_k)]
            sumhkl = int(np.abs(pred['hkl'][i, 0]).sum()) if (queried and cls[0] != other) else -1
            rows.append((pos, int(i), hkl[0], round(sc[0], 4), sumhkl,
                         "yes" if (queried and inlut[cls[0]]) else "no",
                         hkl[1] if top_k > 1 else "", round(sc[1], 4) if top_k > 1 else 0.,
                         hkl[2] if top_k > 2 else "", round(sc[2], 4) if top_k > 2 else 0.,
                         round(float(pred['psi'][i, 0]), 1) if queried else 0.,
                         round(float(twotheta[i]), 3), round(float(chi[i]), 3),
                         round(float(intensity[i]), 1) if intensity is not None else 0.,
                         "yes" if queried else "no"))
        info = ("%s (%s, %s): %d spots shown, %d queried in the pattern, recognition %.0f ms%s"
                % (clf.families.key_material, os.path.basename(self.mlmodelfile), clf.device.type, len(rows),
                   int(pred['queried'].sum()), 1000 * dt,
                   ", model loading %.1f s" % tload if tload > 0.5 else ""))
        key_material = str(self.combokeymaterial.GetValue())
        if key_material != clf.families.key_material:
            info += "  WARNING: model trained for %s, not %s" % (clf.families.key_material, key_material)
        return rows, info

    def OnProposeSpotsML(self, _):
        """fill spots set A with the spots of most confident low index hkl class (neural network classifier)"""
        if not self.ml_model_ready():
            return
        from ..hklclassifier.proposal import propose_spots_set_A
        if int(self.nLUT.GetValue()) > 4:
            wx.MessageBox("With spots set A from the hkl classifier, use LUT Nmax = 3 or 4: the proposed spots are "
                          "those whose recognised hkl is in the LUT, and a larger LUT only slows down the indexing.",
                          "INFO")
            return
        nbspots = min(int(self.nbspotmaxformatching.GetValue()), len(self.current_exp_spot_index_list))
        twotheta, chi, intensity = self.ml_alldata()
        # spots set A indices are positions in the current spots set (not yet indexed spots)
        candidates = np.asarray(self.current_exp_spot_index_list[:nbspots], int)
        position = {int(absidx): k for k, absidx in enumerate(candidates)}
        wx.BeginBusyCursor()
        try:
            proposed, info = propose_spots_set_A(self.mlmodelfile, twotheta, chi, intensity,
                                    **self.ml_geometry(), emax=float(self.emax.GetValue()),
                                    nbproposed=(len(candidates) if self.spread_params()
                                                else int(self.nbproposedspots.GetValue())), candidates=candidates,
                                    nlutmax=int(self.nLUT.GetValue()),
                                    key_material=str(self.combokeymaterial.GetValue()))
        except Exception as err:
            wx.MessageBox("hkl classifier failed: %s" % err, "Error")
            return
        finally:
            wx.EndBusyCursor()
        proposedpos = [position[i] for i in proposed]
        spread = self.spread_params()
        if spread:
            hklscore = {p: (h, sc) for p, h, sc in zip(proposedpos, info['hkl'], info['score'])}
            proposedpos = self.spread_spots(proposedpos, int(self.nbproposedspots.GetValue()), spread)
            info['hkl'] = [hklscore[p][0] for p in proposedpos]
            info['score'] = [hklscore[p][1] for p in proposedpos]
            info['message'] += ", spread (min. sep. %g %s, reached %g): %d spots" % (
                spread[1], "deg" if spread[0] == "angle" else "px", self.spread_lastsep, len(proposedpos))
        if len(proposedpos) < 2:
            wx.MessageBox("Less than 2 spots recognised with enough confidence.\n%s" % info['message'], "INFO")
            return
        if not hasattr(self, 'proposedspots'):
            self.proposedspots = {}
        self.proposedspots['ml'] = (None, (proposedpos, info['message']))
        labels = {p: "[%d %d %d] %.2f" % (tuple(h) + (sc,)) for p, h, sc in zip(proposedpos, info['hkl'], info['score'])}
        self.set_spots_set_A(proposedpos if spread else sorted(proposedpos), 'ml', labels)
        self.sb.SetStatusText("Spots set A = %d spots. %s" % (len(proposedpos), info['message']))

    def OnSpreadMetric(self, _):
        """default minimum separation of the new metric"""
        metric = 'pixel' if self.spreadmetric.GetStringSelection() == 'pixel' else 'angle'
        self.spreadminsep.SetValue("%g" % self.SPREAD_MINSEP[metric])

    def spread_params(self):
        """None if the 'spread' option is off, else (metric 'angle' or 'pixel', minimum separation)"""
        if not self.spreadchck.GetValue():
            return None
        metric = 'pixel' if self.spreadmetric.GetStringSelection() == 'pixel' else 'angle'
        try:
            minsep = float(self.spreadminsep.GetValue())
        except ValueError:
            minsep = -1.
        if minsep <= 0:
            minsep = self.SPREAD_MINSEP[metric]
            self.spreadminsep.SetValue("%g" % minsep)
        return metric, minsep

    def spread_spots(self, positions, n, spread=('angle', 5.)):
        """choose n spots among positions (indices in the current spots set, best first), keeping the priority to
        the best ones with a minimum separation: going down the list, a spot closer than minsep to an already
        chosen one is skipped. If fewer than n spots are chosen, the separation is halved and the skipped spots
        are probed again (in their order), and so on.

        :param spread: (metric 'angle' (deg, between scattering vectors) or 'pixel', minsep)
        :return: list of n positions in the order of selection
        """
        metric, minsep = spread
        positions = [int(p) for p in positions]
        n = min(int(n), len(positions))
        if n <= 1 or len(positions) <= 2:
            return positions[:n]
        absidx = np.asarray(self.current_exp_spot_index_list, int)[positions]
        alldata = self.IndexationParameters["AllDataToIndex"]
        if metric == 'pixel':
            if "data_pixX" in alldata:
                X, Y = np.asarray(alldata["data_pixX"], float), np.asarray(alldata["data_pixY"], float)
            else:
                X, Y = (np.asarray(v, float) for v in self.dataXY_exp)
            xy = np.column_stack((X[absidx], Y[absidx]))
            dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
        else:
            thchi = np.column_stack((np.asarray(alldata["data_theta"], float)[absidx],
                                     np.asarray(alldata["data_chi"], float)[absidx]))
            dist = np.asarray(GT.calculdist_from_thetachi(thchi, thchi), float)
        selected = []
        mindist = np.full(len(positions), np.inf)
        sep = float(minsep)
        while len(selected) < n:
            for k in range(len(positions)):
                if len(selected) >= n:
                    break
                if mindist[k] >= sep:       # not chosen (chosen: mindist = 0) and far enough
                    selected.append(k)
                    mindist = np.minimum(mindist, dist[k])
                    mindist[k] = -1.
            self.spread_lastsep = sep       # separation reached
            sep = 0.5 * sep if sep > 1e-3 else 0.
        return [positions[k] for k in selected]

    def setproposedspots(self, methods, recompute=True):
        """write in spots set A (in increasing order) the spots proposed by the methods and uncheck spots set B

        :param methods: tuple of 'zones', 'triplets', 'neighbours', 'intense'
        :param recompute: False to use the last proposal of a method computed with the same parameters
        """
        if not hasattr(self, 'proposedspots'):
            self.proposedspots = {}
        merged, infos = set(), []
        for method in methods:
            key = self.proposalparameters(method)
            if key is None:
                return
            if recompute or self.proposedspots.get(method, (None,))[0] != key:
                result = self.proposespots(method, key)
                if result is None:
                    return
                self.proposedspots[method] = (key, result)
            proposed, info = self.proposedspots[method][1]
            merged.update(proposed)
            infos.append("%s: %s (%s)" % (method, sorted(proposed), info))

        spread = self.spread_params()
        if spread:   # union of the spread proposals, reordered by farthest point selection (best ones first)
            first = []
            for method in methods:
                first += [p for p in self.proposedspots[method][1][0] if p not in first]
            merged = self.spread_spots(first, len(first), spread)   # all of them: only reordered
        else:
            merged = sorted(merged)
        if len(merged) < 2:
            wx.MessageBox("No spots can be proposed. %s\nTry a larger tolerance." % ". ".join(infos), "INFO")
            return

        source = '+'.join(methods)
        self.set_spots_set_A(merged, 'merge' if source == 'zones+triplets' else source)
        self.sb.SetStatusText("Spots set A = %d proposed spots. %s" % (len(merged), ". ".join(infos)))

    def proposalparameters(self, method):
        """parameters of the proposal of spots of a method: (method, tolerance, nb of spots probed,
        nb of proposed spots, key_material (triplets only)). None if not valid
        """
        try:   # no tolerance for 'neighbours' and 'intense'
            tol = float({'zones': self.zonestol, 'triplets': self.tripletstol}[method].GetValue())
        except ValueError:
            tol = -1
        except KeyError:
            tol = None
        if tol is not None and tol <= 0:
            wx.MessageBox("Tolerance of spots proposal (%s) must be a positive number (deg)" % method, "Error")
            return None
        key_material = None
        if method == 'triplets':
            key_material = str(self.combokeymaterial.GetValue())
            if key_material not in self.dict_Materials:
                wx.MessageBox("Unknown material: %s" % key_material, "Error")
                return None
        return (method, tol, int(self.nbspotmaxformatching.GetValue()), int(self.nbproposedspots.GetValue()),
                key_material, self.spread_params())

    def proposespots(self, method, parameters, nbmaxspots=500):
        """propose spots likely to have low Miller indices.

        Spot indices are those of the spots set used for indexation (see OnStart()): spots not yet indexed,
        limited to 'Spots set Size' (and to the nbmaxspots first spots to limit the computing time)

        :param method: 'zones', 'triplets' or 'neighbours' (see spotsproposal module), or 'intense'
        :param parameters: see proposalparameters()

        :return: list of proposed spots (best first), str info. None if failed
        """
        _, tol, nbspots, nbproposed, key_material, spread = parameters
        nbspots = min(nbspots, len(self.current_exp_spot_index_list), nbmaxspots)
        if nbspots < 5:
            wx.MessageBox("Not enough spots (%d) to propose spots" % nbspots, "Error")
            return None
        index_to_select = np.take(self.current_exp_spot_index_list, np.arange(nbspots))
        twotheta = 2. * np.array(self.IndexationParameters["AllDataToIndex"]["data_theta"])[index_to_select]
        chi = np.array(self.IndexationParameters["AllDataToIndex"]["data_chi"])[index_to_select]

        t0 = time.time()
        wx.BeginBusyCursor()
        try:
            if method == 'zones':
                order, scores, zones = SPROP.rank_spots_by_zones(twotheta, chi, tol=tol)
                info = "%d zone axes, tol. %s deg" % (len(zones), tol)
                scorename = "nb of zone axes"
            elif method == 'intense':
                order, scores = np.arange(nbspots), np.ones(nbspots)
                info, scorename = "most intense spots", "-"
            elif method == 'neighbours':   # all the spots not yet indexed are neighbours
                allind = np.asarray(self.current_exp_spot_index_list, int)
                alldata = self.IndexationParameters["AllDataToIndex"]
                try:
                    detector = SPROP.neighbours_detector(self.defaultParam[:5], self.pixelsize, self.framedim,
                                                         self.kf_direction)
                    order, scores = SPROP.rank_spots_by_neighbours(
                        2. * np.asarray(alldata["data_theta"], float)[allind],
                        np.asarray(alldata["data_chi"], float)[allind], detector, nb_probed=nbspots)
                except Exception as err:   # noqa: BLE001  (geometry not handled, numba missing)
                    wx.MessageBox("Spots can not be proposed from their neighbourhood: %s" % err, "Error")
                    return None
                info, scorename = "zone lines and neighbourhood", "probability of low indices"
            else:
                order, scores = SPROP.rank_spots_by_triplets(twotheta, chi, self.dict_Materials[key_material][1],
                                                            maxindex=2, tol=tol)
                info = "%s, tol. %s deg" % (key_material, tol)
                scorename = "nb of triplets"
        finally:
            wx.EndBusyCursor()

        npool = nbspots if spread else nbproposed      # spread: all the spots with a score, best first
        proposed = [int(spot) for spot in order[:min(npool, nbspots)] if scores[spot] > 0]
        if spread:
            npool = len(proposed)
            proposed = self.spread_spots(proposed, nbproposed, spread)
            info += ", spread among %d (min. sep. %g %s, reached %g)" % (npool, spread[1], "deg" if spread[0] == "angle" else "px",
                                                                          self.spread_lastsep)
        print("Proposed spots (%s) among the %d first spots, %s, %.1f s" % (method, nbspots, info, time.time() - t0))
        print("spot index: %s  (best first)" % scorename)
        for spot in proposed:
            print("%5d: %.4g" % (spot, scores[spot]))
        return proposed, info

    def readspotssetctrl(self, txtctrl):
        """read, parse a spotset txtctrl: '5', '[0,3,8]', 'to12' (0 to 12 included), '80to90' (80 to 90 included),
        '0to5, 10' ... (see ISS.parse_spots_set())

        :return: spot index (int) or list of spot indices, nb of spots, True if the set is 0 to n
        """
        spot_list = str(txtctrl.GetValue()).strip()

        if not spot_list or spot_list.startswith("-"):
            return 0, 1, False
        try:
            spots = ISS.parse_spots_set(spot_list)
        except ValueError:
            return 0, 1, False

        if len(spots) == 1:
            return spots[0], 1, False
        return spots, len(spots), spots == list(range(len(spots)))

    def parse_spotssetctrls(self):
        """
        parse txtctrls of spotsset A and B
        """
        #----------   Spots set Selection for mutual angle computation
        spotsB = None

        spotsA, nbA, _ = self.readspotssetctrl(self.spotlistA)

        if nbA == 1:
            maxindA = spotsA
        else:
            maxindA = max(spotsA)

        #spotB is not checked
        if not self.setBchck.GetValue():
            if nbA == 1:
                wx.MessageBox("if only spots set A is checked, you must provide a set of spots "
                "by filling 'to5' or '[5,1,4,3]'", "Error")
                return None, None, None, None, None

            nbmax_probed = maxindA + 1
            spot_index_central = spotsA
            nb_central_spots = nbA
            # this is a range set
            if (nbA - 1) == maxindA:
                spotssettype = 'rangeset'
            # this is a list of spots
            else:
                spotssettype = 'listsetA'

            spotsB = np.arange(0, nbmax_probed)

        #spotB is checked
        else:
            spotsB, nbB, israngeB = self.readspotssetctrl(self.spotlistB)
            if nbB == 1 and not isinstance(spotsB, (list, tuple, np.ndarray)) and spotsB == 0:
                wx.MessageBox("if Spots Set B is checked, please provide a valid set of spots "
                              "by filling 'to5' or '[5,1,4,3]'", "Error")
                return None, None, None, None, None

            nbmax_probed = nbB
            spot_index_central = spotsA
            nb_central_spots = nbA
            # case of [5,3,6,17] with B = to18
            if maxindA < nbmax_probed and israngeB:
                spotssettype = 'rangeset'
            # case of [5,3,6,17] with B = to5
            else:
                spotssettype = 'listsetAB'

        return spotssettype, spot_index_central, nb_central_spots, nbmax_probed, spotsB


    def OnStart(self, _):
        """
        starts automatic (classical) indexation:

        Recognition is based on the angular distance between two spots from a set of distances
        """
        verboselevel = int(self.verboselevel.GetValue())
        verbose = verboselevel
        t0 = time.time()

        energy_max = int(self.emax.GetValue())

        ResolutionAngstrom = self.ResolutionAngstromctrl.GetValue()
        if ResolutionAngstrom == "False":
            ResolutionAngstrom = False
        else:
            ResolutionAngstrom = float(ResolutionAngstrom)
        
        if verbose>0: print("ResolutionAngstrom in OnStart Classical indexation: ", ResolutionAngstrom)

        self.key_material = str(self.combokeymaterial.GetValue())
        latticeparams = self.dict_Materials[self.key_material][1]
        B = CP.calc_B_RR(latticeparams)

        # read maximum index of hkl for building angles Look Up Table(LUT)
        nLUT = self.nLUT.GetValue()
        try:
            n = int(nLUT)
            if n > 7:
                wx.MessageBox("! LUT Nmax is too high!\n This value is set to 7 ", "INFO")
            elif n < 1:
                wx.MessageBox("! LUT Nmax is not positive!\n This value is set to 1 ", "INFO")
            n = min(7, n)
            n = max(1, n)
        except ValueError:
            print("!!  maximum index for building LUT is not an integer   !!!")
            wx.MessageBox("! LUT Nmax is not an integer!\n This value is set to 3 ", "INFO")
            n = 3

        rough_tolangle = float(self.DRTA.GetValue())
        fine_tolangle = float(self.MTA.GetValue())
        Minimum_MatchesNb = int(self.MNMS.GetValue())
        #         print "Recognition tolerance angle ", rough_tolangle
        #         print "Matching tolerance angle ", fine_tolangle

        #----------   Spots set Selection for mutual angle computation
        (spotssettype,
         spot_index_central,
         nb_central_spots,
         nbmax_probed, spotsB) = self.parse_spotssetctrls()
        
        if verbose>0:
            print("--spotssettype --    ",spotssettype)
            print("--spot_index_central --    ",spot_index_central)
            print("--nb_central_spots --    ",nb_central_spots)
            print("--nbmax_probed --    ",nbmax_probed)
            print("--spotsB --    ",spotsB)
            print("-------------------\n") 
        

        # TODO spot_index_central and spotsB to be combined to find UBS
        #------------------------------------------------

        # whole exp.data spots dict
        #         self.IndexationParameters['AllDataToIndex']
        self.data_theta = self.IndexationParameters["AllDataToIndex"]["data_theta"]
        self.data_chi = self.IndexationParameters["AllDataToIndex"]["data_chi"]
        self.data_I = self.IndexationParameters["AllDataToIndex"]["data_I"]
        self.dataXY_exp = (self.IndexationParameters["AllDataToIndex"]["data_pixX"],
                            self.IndexationParameters["AllDataToIndex"]["data_pixY"])

        # there is no precomputed angular distances between spots
        if not self.ClassicalIndexation_Tabledist:
            # Selection of spots among the whole data
            # MSSS number
            MatchingSpotSetSize = int(self.nbspotmaxformatching.GetValue())

            # select 1rstly spots that have not been indexed and 2ndly reduced list by user
            index_to_select = np.take(self.current_exp_spot_index_list,
                                        np.arange(MatchingSpotSetSize))

            self.select_theta = self.data_theta[index_to_select]
            self.select_chi = self.data_chi[index_to_select]
            self.select_I = self.data_I[index_to_select]

            # print("index_to_select", index_to_select)
            # print("len self.dataXY_exp[0]", len(self.dataXY_exp[0]))

            self.select_dataX = self.dataXY_exp[0][index_to_select]
            self.select_dataY = self.dataXY_exp[1][index_to_select]
            # print select_theta
            # print select_chi
            if spotssettype in ("rangeset", ):
                listcouple = np.array([self.select_theta, self.select_chi]).T
                # compute angles between spots
                Tabledistance = GT.calculdist_from_thetachi(listcouple, listcouple)

            #             # with CYTHON
            #             import angulardist
            #             listcouple = np.array([2.*self.select_theta, self.select_chi]).T
            #             lc = listcouple.copy(order='c')
            #             Tabledistance = angulardist.calculdist_from_2thetachi(lc, lc)
        else:
            print("Preset Tabledistance is Not implemented !")
            return

        self.data = (2 * self.select_theta, self.select_chi, self.select_I, self.DataPlot_filename)

        self.select_dataXY = (self.select_dataX, self.select_dataY)

        # detector geometry
        detectorparameters = {}
        detectorparameters["kf_direction"] = self.kf_direction
        detectorparameters["detectorparameters"] = self.defaultParam
        detectorparameters["detectordiameter"] = self.detectordiameter
        detectorparameters["pixelsize"] = self.pixelsize
        detectorparameters["dim"] = self.framedim

        restrictLUT_cubicSymmetry = True
        set_central_spots_hkl = None

        if self.kf_direction in ('Z>0',):
            LUTfraction = 1/2.
        elif self.kf_direction in ('X>0','X<0'):
            LUTfraction = 1

        if self.sethklchck.GetValue():
            strhkl = str(self.sethklcentral.GetValue())[1:-1].split(",")

            if not self.spotlistB.GetValue():
                wx.MessageBox('Please check Spots Set B', 'INFO')

            H, K, L = strhkl
            H, K, L = int(H), int(K), int(L)
            # LUT with cubic symmetry does not have negative L
            if L < 0:
                restrictLUT_cubicSymmetry = False

            set_central_spots_hkl = [[int(H), int(K), int(L)]]

        # restrict LUT if allowed and if crystal is cubic
        restrictLUT_cubicSymmetry = restrictLUT_cubicSymmetry and CP.hasCubicSymmetry(
            self.key_material, dictmaterials=self.dict_Materials)

        if verbose>0:
            print("set_central_spots_hkl      :", set_central_spots_hkl)
            print("restrictLUT_cubicSymmetry  :", restrictLUT_cubicSymmetry)

        LUT_with_rules = self.applyrulesLUT.GetValue()

        self.getparams_for_irpfile()
        if self.IndexationParameters["writefolder"] is None:
            self.IndexationParameters["writefolder"] = OSLFGUI.askUserForDirname(self)
        fullpathirp = os.path.join(self.IndexationParameters["writefolder"],self.output_irp.GetValue())
        self.Save_irp_configfile(outputfile=fullpathirp)

        self.textprocess.SetLabel("Processing Indexation")
        self.gauge.SetRange(nbmax_probed * nb_central_spots)

        def _search():   # run in a background thread: the board stays responsive (Stop button)
            nonlocal spotsB
            res = ([], [])

            if verbose>0:
                print('To decide to use getOrientMatrices() or getOrientMatrices_fromTwoSets()')
                print('spotssettype   :', spotssettype)

            if spotssettype in ("rangeset", ):
                res = INDEX.getOrientMatrices(spot_index_central,
                                        energy_max,
                                        Tabledistance[:nbmax_probed, :nbmax_probed],
                                        self.select_theta,
                                        self.select_chi,
                                        n=n,
                                        ResolutionAngstrom=ResolutionAngstrom,
                                        B=B,
                                        cubicSymmetry=restrictLUT_cubicSymmetry,
                                        hexagonalSymmetry=CP.isHexagonal(latticeparams),
                                        LUT=None,
                                        LUT_tol_angle=rough_tolangle,
                                        MR_tol_angle=fine_tolangle,
                                        Minimum_Nb_Matches=Minimum_MatchesNb,
                                        key_material=self.key_material,
                                        plot=0,
                                        verbose=verboselevel-1,
                                        detectorparameters=detectorparameters,
                                        addMatrix=None,  # To add a priori good candidates...
                                        set_central_spots_hkl=set_central_spots_hkl,
                                        verbosedetails=verboselevel,  # verbosedetails,
                                        gauge=_GaugeProxy(self.gauge),   # (updated from the GUI thread)
                                        dictmaterials=self.IndexationParameters['dict_Materials'],
                                        MaxRadiusHKL=False,#True could be OK for this workflow
                                        LUT_with_rules=LUT_with_rules,
                                        excludespotspairs=None,
                                        LUTfraction=LUTfraction,
                                        useparallelcomputing=True)

            elif spotssettype in ('listsetA', 'listsetAB', ):
                # and spotsB is checked
                if spotssettype in ('listsetA', ):
                    spotsB = spot_index_central

                if verbose>4:
                    print('arguments of  getOrientMatrices_fromTwoSets()')
                    print("--->")
                    print('spot_index_central',spot_index_central)
                    print('spotsB',spotsB)
                    print('energy_max', energy_max)
                    print('self.select_theta', self.select_theta)
                    print('self.select_chi', self.select_chi)
                    print('n', n)
                    print('self.key_material', self.key_material)
                    print('rough_tolangle', rough_tolangle)
                    print('detectorparameters', detectorparameters)
                    print('set_central_spots_hkl', set_central_spots_hkl)
                    print('Minimum_MatchesNb', Minimum_MatchesNb)
                    print('LUT_with_rules', LUT_with_rules)
                    print('LUTfraction', LUTfraction)

                res = INDEX.getOrientMatrices_fromTwoSets(spot_index_central, spotsB,
                                    energy_max, self.select_theta, self.select_chi,
                                    n, self.key_material, rough_tolangle,
                                    detectorparameters,
                                    set_hkl_1=set_central_spots_hkl,
                                    minimumNbMatches=Minimum_MatchesNb,
                                    LUT_with_rules=LUT_with_rules,
                                    excludespotspairs=None,
                                    LUTfraction=LUTfraction,
                                    verbose=verboselevel-1)
            return res

        res, stopped = self._run_stoppable(_search)
        if stopped:
            self.textprocess.SetLabel("Indexation stopped")
            if len(res[0]) == 0:
                wx.MessageBox('Indexation stopped: no solution found before the stop', 'INFO')
                return
            print(f'Indexation stopped: {len(res[0])} solution(s) found before the stop')

        if len(res[0]) > 0:
            self.bestmatrices, stats_res = res
            self.bestmatrices = [np.asarray(matrix, dtype=float) for matrix in self.bestmatrices]
            print('getOrientMatrices_SubSpotsSets found %d solutions'%len(res[0]))
        else:
            wx.MessageBox('Sorry! Nothing found !!\nTry to increase nLUT or the nb of spots '
                                                            'probed in spots sets A and B')
            return

        # Update DataSet Object
        if self.DataSet is None:
            print("self.bestmatrices, stats_res")
            print(self.bestmatrices, stats_res)
            return

        self.DataSet.key_material = self.key_material
        self.DataSet.emin = 5
        self.DataSet.emax = energy_max

        self.textprocess.SetLabel("Indexation Completed")

        print("General stats_res before filtering and removing duplicates", stats_res)
        nb_solutions = len(self.bestmatrices)

        keep_only_equivalent = CP.isCubic(self.dict_Materials[self.key_material][1])

        if set_central_spots_hkl not in (None, [None]):
            keep_only_equivalent = False

        # print("self.bestmatrices before")
        if verbose>0:
            for ra, ub in enumerate(self.bestmatrices):
                print("\nrank : %d" % ra)
                print(ub)

        if self.writestatsfile.GetValue():
            statsfilename = str(self.indexingstatstctrl.GetValue())
            fullpathstats = os.path.join(self.IndexationParameters["writefolder"], statsfilename)
            print("Writing indexing stats (before filtering) in %s" % fullpathstats)

            IOLT.write_statsfile(fullpathstats, stats_res, self.bestmatrices)

            

        if nb_solutions > 1:
            print("Merging matrices ")
            # print("keep_only_equivalent = %s" % keep_only_equivalent)
            self.bestmatrices, stats_res = ISS.MergeSortand_RemoveDuplicates(
                                                        self.bestmatrices,
                                                        stats_res,
                                                        Minimum_MatchesNb,
                                                        tol=0.005,
                                                        verbose=verbose-1,
                                                        keep_only_equivalent=keep_only_equivalent,
                                                    )
            self.bestmatrices = [np.asarray(matrix, dtype=float) for matrix in self.bestmatrices]

        print("stats_res", stats_res)
        nb_solutions = len(self.bestmatrices)
        # print("self.bestmatrices after")
        # for ra, ub in enumerate(self.bestmatrices):
        #     print("\nrank : %d" % ra)
        #     print(ub)
        computingtime = time.time()-t0
        print('Computing time ===> %.2f' % computingtime)

        print("spot_index_central", spot_index_central)

        if nb_solutions:
            if verboselevel>0:
                print("%d matrice(s) found" % nb_solutions)
                print("self.bestmatrices")
                print(self.bestmatrices)
                print("\nEach Matrix is stored in 'MatIndex_#' for further simulation")
            for k in range(nb_solutions):
                self.dict_Rot["MatIndex_%d" % (k + 1)] = self.bestmatrices[k]

            stats_properformat = []
            for elem in stats_res:
                elem[0] = int(elem[0])
                elem[1] = int(elem[1])
                stats_properformat.append(tuple(elem))

            simulparameters = {}
            simulparameters["detectordiameter"] = self.detectordiameter
            simulparameters["kf_direction"] = self.kf_direction
            simulparameters["detectordistance"] = self.defaultParam[0]
            simulparameters["pixelsize"] = self.pixelsize

            # a single central point were used for distance recognition
            if nb_central_spots == 1:

                self.TwicethetaChi_solution = [0 for k_solution in range(nb_solutions)]
                paramsimul = []

                emax = int(self.emax.GetValue())
                emin = 5

                for k_solution in range(nb_solutions):

                    orientmatrix = self.bestmatrices[k_solution]

                    # only orientmatrix, self.key_material are used ----------------------
                    vecteurref = np.eye(3)  # means: a* // X, b* // Y, c* //Z
                    # old definition of grain
                    grain = [vecteurref, [1, 1, 1], orientmatrix, self.key_material]
                    # ------------------------------------------------------------------

                    # normally in this method fastcompute = 1, gives 2theta, chi
                    TwicethetaChi = LT.SimulateResult(grain, emin, emax,
                                                        simulparameters,
                                                        ResolutionAngstrom=ResolutionAngstrom,
                                                        fastcompute=1,
                                                        dictmaterials=self.IndexationParameters['dict_Materials'])
                    self.TwicethetaChi_solution[k_solution] = TwicethetaChi

                    paramsimul.append((grain, emin, emax))

                    # to plot best results
                    if self.showplotBox.GetValue():

                        print("Plotting result for emin, emax = %.2f,%.2f"
                            % (emin, int(self.emax.GetValue())))
                        print("#central spot: %d" % spot_index_central)

                        title = ("Classical Indexation Result Plot :  #central spot: %d  solution # %d"
                            % (spot_index_central, k_solution))

                        plotresult = Plot_RefineFrame(self,
                                                        -1,
                                                        title,
                                                        datatype="2thetachi",
                                                        key_material=self.key_material,
                                                        kf_direction=self.kf_direction,
                                                        Params_to_simulPattern=(grain, emin, energy_max),
                                                        ResolutionAngstrom=ResolutionAngstrom,
                                                        MATR=fine_tolangle,
                                                        CCDdetectorparameters=self.CCDdetectorparameters,
                                                        IndexationParameters=self.IndexationParameters,
                                                        StorageDict=self.StorageDict,
                                                        DataSetObject=self.DataSet)

                        plotresult.Show(True)

            # many central points were used for distance recognition
            elif nb_central_spots > 1:

                nb_to_plot = nb_solutions

                emin = 5

                print("Plotting result for emin, emax = %.2f,%.2f"
                    % (emin, int(self.emax.GetValue())))
                self.TwicethetaChi_solution = [0 for m in range(nb_to_plot)]
                paramsimul = []

                emax = float(self.emax.GetValue())

                for m in range(nb_to_plot):

                    orientmatrix = self.bestmatrices[m]

                    # only orientmatrix, self.key_material are used ----------------------
                    vecteurref = np.eye(3)
                    # old definition of grain
                    grain = [vecteurref, [1, 1, 1], orientmatrix, self.key_material]

                    # update of grain definition is done in SimulateResult()
                    # ------------------------------------------------------------------

                    TwicethetaChi = LT.SimulateResult(grain,
                                                        5,
                                                        emax,
                                                        simulparameters,
                                                        ResolutionAngstrom=ResolutionAngstrom,
                                                        fastcompute=1)

                    self.TwicethetaChi_solution[m] = TwicethetaChi
                    emax = int(self.emax.GetValue())
                    paramsimul.append((grain, emin, emax))

                    if self.showplotBox.GetValue():  # to plot best results selected a priori by user
                        title = "Classical Indexation Result Plot"

                        plotresult = Plot_RefineFrame(self,
                                                -1,
                                                title,
                                                data_added=[TwicethetaChi[0], -TwicethetaChi[1]],
                                                kf_direction=self.kf_direction,
                                                datatype="2thetachi",
                                                key_material=self.key_material,
                                                Params_to_simulPattern=(grain, emin, self.emax.GetValue()),
                                                ResolutionAngstrom=ResolutionAngstrom,
                                                CCDdetectorparameters=self.CCDdetectorparameters,
                                                IndexationParameters=self.IndexationParameters,
                                                StorageDict=self.StorageDict,
                                                DataSetObject=self.DataSet)

                        plotresult.Show(True)

            self.IndexationParameters["paramsimul"] = paramsimul
            self.IndexationParameters["bestmatrices"] = self.bestmatrices
            self.IndexationParameters["TwicethetaChi_solutions"] = self.TwicethetaChi_solution
            # display "statistical" results

            #print('self.IndexationParameters before RecognitionResultCheckBox ',self.IndexationParameters)
            RRCBClassical = RecognitionResultCheckBox(self, -1,
                                                    "Screening Distances Indexation Solutions",
                                                    stats_properformat,
                                                    self.data,
                                                    rough_tolangle,
                                                    fine_tolangle,
                                                    key_material=self.key_material,
                                                    emax=emax,
                                                    ResolutionAngstrom=ResolutionAngstrom,
                                                    kf_direction=self.kf_direction,
                                                    datatype="2thetachi",
                                                    data_2thetachi=(2.0 * self.select_theta, self.select_chi),
                                                    data_XY=self.select_dataXY,
                                                    CCDdetectorparameters=self.CCDdetectorparameters,
                                                    IndexationParameters=self.IndexationParameters,
                                                    StorageDict=self.StorageDict,
                                                    mainframe="billframerc",  # self.mainframe
                                                    DataSetObject=self.DataSet)

            RRCBClassical.Show(True)

            self.indexation_index += 1
            pos_ = self.config_irp_filename[::-1].find("_")
            pos_ = len(self.config_irp_filename) - (pos_ + 1)
            self.config_irp_filename = (
                self.config_irp_filename[:pos_] + "_%d.irp" % self.indexation_index)
            self.output_irp.SetValue(self.config_irp_filename)

        else:  # any matrix was found
            print("!!  Nothing found   !!!")
            wx.MessageBox(
                "! NOTHING FOUND !\nTry to reduce the Minimum Number Matched Spots to catch something!",
                "INFO")

    def _run_stoppable(self, func):
        """run func() (indexation) in a background thread while the board stays responsive (Stop button).
        Returns (result of func, True if stopped by the Stop button)"""
        INDEX.clear_stop()
        out = {}

        def target():
            try:
                out['res'] = func()
            except Exception as err:   # re-raised in the GUI thread
                out['err'] = err

        thread = threading.Thread(target=target, daemon=True)
        self._running = True
        self.StartButton.Disable()
        self.StopButton.Enable()
        thread.start()
        try:
            while thread.is_alive():
                wx.GetApp().Yield(True)   # events of the board (Stop, Quit, gauge updates)
                thread.join(0.05)
        finally:
            self._running = False
            self.StartButton.Enable()
            self.StopButton.Disable()
        stopped = INDEX.stop_requested()
        INDEX.clear_stop()
        if self._quit_after_stop:
            wx.CallAfter(self.Close)
        if 'err' in out:
            raise out['err']
        return out.get('res', ([], [])), stopped

    def OnStop(self, _):
        """stop the running indexation safely (solutions found so far kept)"""
        if self._running:
            INDEX.request_stop()
            self.StopButton.Disable()
            self.textprocess.SetLabel("Stopping indexation...")

    def OnQuit(self, _):
        """ quit (a running indexation is stopped first)
        """
        if self._running:
            self._quit_after_stop = True
            self.OnStop(None)
            return
        self.Close()

def _fmt_state(info):
    state = info.get('state', '?')
    if state in ('training', 'stopped', 'interrupted') and info.get('epochs'):
        state += ' %d/%d' % (info.get('epoch', 0), info['epochs'])
    return state


class HKLModelsFrame(wx.Frame):
    """library of the hkl classifier models: choose a model for the indexation board, or train a new one for the
    selected material and the detector geometry of the data (detached job, see hklclassifier.build_model)"""

    columns = (("name", 230), ("material", 70), ("detector", 95), ("dd", 60), ("xcen", 65), ("ycen", 65),
               ("xbet", 50), ("xgam", 50), ("geometry", 120), ("lattice", 200), ("state", 95), ("top1", 50),
               ("top5", 50), ("folder", 300))

    def __init__(self, board):
        from ..hklclassifier import library as MLLIB
        self.LIB = MLLIB
        wx.Frame.__init__(self, board, -1, "hkl classifier models", size=(1300, 820))
        self.board = board
        self.infos = []
        panel = wx.Panel(self)
        font3 = wx.Font(10, wx.MODERN, wx.NORMAL, wx.BOLD)

        self.datatxt = wx.StaticText(panel, -1, "")
        self.modelsdir = wx.TextCtrl(panel, -1, MLLIB.models_dir(), size=(600, -1), style=wx.TE_PROCESS_ENTER)
        modelsdirbtn = wx.Button(panel, -1, "...", size=(40, -1))
        modelsdirapply = wx.Button(panel, -1, "Set")
        self.modelsdir.Bind(wx.EVT_TEXT_ENTER, self.OnSetModelsDir)
        modelsdirapply.Bind(wx.EVT_BUTTON, self.OnSetModelsDir)
        modelsdirbtn.Bind(wx.EVT_BUTTON, self.OnBrowseModelsDir)
        self.modelsdir.SetToolTipString('Folder of your trained models (bookmarked: kept for the next sessions, in '
            '~/.lauetools/hklclassifier_settings.json). New models are saved there, and the automatic choice of the '
            'model searches it (+ ~/.lauetools/hklclassifier_models and the models distributed with LaueTools). '
            'Press Enter or "Set" to apply.')
        self.listctrl = wx.ListCtrl(panel, -1, style=wx.LC_REPORT | wx.LC_SINGLE_SEL | wx.LC_HRULES | wx.LC_VRULES)
        for k, (name, width) in enumerate(self.columns):
            self.listctrl.InsertColumn(k, name, width=width)
        self.listctrl.Bind(wx.EVT_LIST_ITEM_ACTIVATED, self.OnUse)
        usebtn = wx.Button(panel, -1, "Use selected")
        browsebtn = wx.Button(panel, -1, "Browse .pt file...")
        refreshbtn = wx.Button(panel, -1, "Refresh")
        logbtn = wx.Button(panel, -1, "Show log")
        stopbtn = wx.Button(panel, -1, "Stop training")
        closebtn = wx.Button(panel, -1, "Close")
        usebtn.Bind(wx.EVT_BUTTON, self.OnUse)
        browsebtn.Bind(wx.EVT_BUTTON, self.OnBrowse)
        refreshbtn.Bind(wx.EVT_BUTTON, lambda _: self.refresh())
        logbtn.Bind(wx.EVT_BUTTON, self.OnLog)
        stopbtn.Bind(wx.EVT_BUTTON, self.OnStopTraining)
        closebtn.Bind(wx.EVT_BUTTON, lambda _: self.Close())

        # ---- training of a new model
        self.traintitle = wx.StaticText(panel, -1, "")
        self.traintitle.SetFont(font3)
        key, _ = board.ml_material()
        calib = board.ml_geometry()['calib']
        self.calibctrls = [wx.TextCtrl(panel, -1, "%g" % float(v), size=(85, -1)) for v in calib]
        calibdatabtn = wx.Button(panel, -1, "from data")
        calibdatabtn.Bind(wx.EVT_BUTTON, self.OnCalibFromData)
        # lattice parameters of the training: uniform random in [min, max] per simulated pattern
        self.latmin = [wx.TextCtrl(panel, -1, "", size=(75, -1)) for _ in range(6)]
        self.latmax = [wx.TextCtrl(panel, -1, "", size=(75, -1)) for _ in range(6)]
        self.latpct = wx.TextCtrl(panel, -1, "1", size=(45, -1))
        latpctbtn = wx.Button(panel, -1, "set +-% (a b c)")
        latnombtn = wx.Button(panel, -1, "nominal")
        latpctbtn.Bind(wx.EVT_BUTTON, self.OnLatticePercent)
        latnombtn.Bind(wx.EVT_BUTTON, lambda _: self.set_lattice_fields())
        self.lattice_material = None
        self.set_lattice_fields()
        try:
            emax = int(board.emax.GetValue())
        except (TypeError, ValueError):
            emax = 22
        self.trainname = wx.TextCtrl(panel, -1, MLLIB.default_name(key, calib, board.CCDLabel), size=(330, -1))
        self.npatterns = wx.SpinCtrl(panel, -1, "20000", size=(100, -1), min=500, max=200000)
        self.nval = wx.SpinCtrl(panel, -1, "500", size=(80, -1), min=100, max=10000)
        self.epochs = wx.SpinCtrl(panel, -1, "8", size=(70, -1), min=1, max=50)
        self.grains = wx.TextCtrl(panel, -1, "6 20", size=(70, -1))
        self.emin = wx.TextCtrl(panel, -1, "4 8", size=(70, -1))
        self.emaxrange = wx.TextCtrl(panel, -1, "%d %d" % (emax - 1, emax + 5), size=(70, -1))
        materials = ["none"] + sorted(str(m) for m in board.dict_Materials)
        self.clutter = wx.ComboBox(panel, -1, "none", choices=materials, size=(130, -1))
        self.cluttergrains = wx.TextCtrl(panel, -1, "0 6", size=(70, -1))
        self.kmax = wx.SpinCtrl(panel, -1, "400", size=(80, -1), min=32, max=1000)
        self.minvisible = wx.TextCtrl(panel, -1, "0.8", size=(50, -1))
        self.workers = wx.SpinCtrl(panel, -1, str(max(1, min(64, (os.cpu_count() or 2) - 2))), size=(70, -1),
                                   min=1, max=max(1, os.cpu_count() or 1))
        # training data folder: the models folder unless another one is bookmarked
        self.datadir_follows = not (os.environ.get(MLLIB.ENV_DATA_DIR) or MLLIB.get_settings().get('data_dir'))
        self.datadir = wx.TextCtrl(panel, -1, MLLIB.default_data_dir(), size=(600, -1))
        self.datadir.Bind(wx.EVT_TEXT, self.OnEditDataDir)
        datadirbtn = wx.Button(panel, -1, "...", size=(40, -1))
        self.keepdata = wx.CheckBox(panel, -1, "keep training data")
        self.estimatetxt = wx.StaticText(panel, -1, "")
        self.spacetxt = wx.StaticText(panel, -1, "")
        try:
            import torch
            self.gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        except ImportError:
            self.gpu = None
        trainbtn = wx.Button(panel, -1, "Train new model", size=(-1, 40))
        trainbtn.SetFont(font3)
        datadirbtn.Bind(wx.EVT_BUTTON, self.OnDataDir)
        trainbtn.Bind(wx.EVT_BUTTON, self.OnTrain)
        for ctrl in (self.npatterns, self.nval, self.epochs):
            ctrl.Bind(wx.EVT_SPINCTRL, self.update_estimate)
            ctrl.Bind(wx.EVT_TEXT, self.update_estimate)

        self.listctrl.SetToolTipString('Trained models of the library (your folder + the models distributed with '
            'LaueTools) and training jobs. geometry: difference between the training calibration and the one of '
            'the data (ok: within 1.5 mm, 20 px, 0.3 deg, same detector). Double click: use the model.')
        usebtn.SetToolTipString('Use the selected model for "HKL classifier (ML)" and "HKL query...". '
            'A model being trained can be used (checkpoint of the last finished epoch).')
        stopbtn.SetToolTipString('Stop the selected training job: the checkpoint of the last finished epoch is kept')
        tips = {self.trainname: 'Name of the model (files <name>_hklnet.pt, _info.json, .log in the models folder)',
                self.npatterns: 'Number of simulated training patterns (~135 samples each). 20000: ~1-3 h on GPU',
                self.nval: 'Number of simulated validation patterns',
                self.epochs: 'Number of training epochs (the checkpoint is written after each epoch)',
                self.grains: 'min max number of grains of the material in a simulated pattern',
                self.emin: 'range (keV) of the random Emin of the simulated patterns',
                self.emaxrange: 'range (keV) of the random Emax of the simulated patterns (bandpass of the data)',
                self.clutter: 'second phase of the sample (e.g. Cr in Zr): its spots are simulated as "other" spots',
                self.cluttergrains: 'min max number of grains of the second phase in a simulated pattern',
                self.kmax: 'max number of neighbours of a spot within 16 deg (400 for dense multigrain patterns)',
                self.minvisible: 'spots are queried only if this fraction of their neighbourhood is on the detector',
                self.workers: 'number of processes for the simulation',
                self.datadir: 'folder of the temporary training data (several GB, deleted at the end unless kept). '
                              'Default: the models folder. Its free space is checked.',
                calibdatabtn: 'calibration of the data of the indexation board',
                self.latpct: 'relative range (%) of a, b, c around the lattice of the material',
                latpctbtn: 'min max of a, b, c = lattice of the material x (1 -+ this %), angles unchanged',
                latnombtn: 'min = max = lattice parameters of the material (only the small random strain, 0.3 %)'}
        for ctrl, name in zip(self.calibctrls, ('dd (mm)', 'xcen (pixel)', 'ycen (pixel)', 'xbet (deg)', 'xgam (deg)')):
            tips[ctrl] = ('%s: detector calibration of the training (default: the one of the data). A model is '
                          'chosen automatically for data whose calibration is within 1.5 mm, 20 px, 0.3 deg.' % name)
        lattip = ('%s %s: lattice parameters of the training, each simulated pattern has random lattice parameters '
                  'uniform in [min, max] (+ a 0.3 %% random strain). Parameters equal in the material (e.g. a = b, '
                  'alpha = beta = gamma) with the same range stay equal (symmetry kept). min = max: fixed value. '
                  'A wider range makes the model usable for more lattices (solid solutions, thermal expansion, '
                  'strain), at the cost of some accuracy. The model is chosen automatically for data whose lattice is '
                  'within 2 %% of the range.')
        for k, name in enumerate(('a (A)', 'b (A)', 'c (A)', 'alpha (deg)', 'beta (deg)', 'gamma (deg)')):
            tips[self.latmin[k]] = lattip % ("min", name)
            tips[self.latmax[k]] = lattip % ("max", name)
        for ctrl, tip in tips.items():
            ctrl.SetToolTipString(tip)

        # ---- layout
        h1 = wx.BoxSizer(wx.HORIZONTAL)
        for b in (usebtn, browsebtn, refreshbtn, logbtn, stopbtn):
            h1.Add(b, 0, wx.ALL, 5)
        h1.AddStretchSpacer(1)
        h1.Add(closebtn, 0, wx.ALL, 5)

        def row(*items):
            h = wx.BoxSizer(wx.HORIZONTAL)
            for it in items:
                if isinstance(it, str):
                    h.Add(wx.StaticText(panel, -1, it), 0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT | wx.RIGHT, 5)
                else:
                    h.Add(it, 0, wx.ALL, 3)
            return h

        vbox = wx.BoxSizer(wx.VERTICAL)
        vbox.Add(self.datatxt, 0, wx.EXPAND | wx.ALL, 5)
        vbox.Add(row("models folder", self.modelsdir, modelsdirbtn, modelsdirapply), 0)
        vbox.Add(self.listctrl, 1, wx.EXPAND | wx.ALL, 5)
        vbox.Add(h1, 0, wx.EXPAND)
        vbox.Add(wx.StaticLine(panel, -1), 0, wx.EXPAND | wx.ALL, 5)
        vbox.Add(self.traintitle, 0, wx.EXPAND | wx.ALL, 5)
        vbox.Add(row("calibration:  dd", self.calibctrls[0], "xcen", self.calibctrls[1], "ycen", self.calibctrls[2],
                     "xbet", self.calibctrls[3], "xgam", self.calibctrls[4], calibdatabtn,
                     "detector %s" % board.CCDLabel), 0)
        latbox = wx.FlexGridSizer(3, 7, 2, 4)
        latbox.Add(wx.StaticText(panel, -1, ""))
        for name in ("a (A)", "b (A)", "c (A)", "alpha", "beta", "gamma"):
            latbox.Add(wx.StaticText(panel, -1, name), 0, wx.ALIGN_CENTER_HORIZONTAL)
        for label, ctrls in (("lattice min", self.latmin), ("lattice max", self.latmax)):
            latbox.Add(wx.StaticText(panel, -1, label), 0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT | wx.RIGHT, 5)
            for c in ctrls:
                latbox.Add(c, 0)
        hlat = wx.BoxSizer(wx.HORIZONTAL)
        hlat.Add(latbox, 0, wx.ALL, 3)
        vlatb = wx.BoxSizer(wx.VERTICAL)
        vlatb.AddStretchSpacer(1)
        vlatb.Add(row("+-", self.latpct, "%", latpctbtn, latnombtn), 0)
        hlat.Add(vlatb, 0, wx.EXPAND | wx.LEFT, 10)
        vbox.Add(hlat, 0)
        vbox.Add(row("name", self.trainname, "training patterns", self.npatterns, "validation", self.nval,
                     "epochs", self.epochs), 0)
        vbox.Add(row("grains", self.grains, "Emin range", self.emin, "Emax range", self.emaxrange,
                     "2nd phase", self.clutter, "its grains", self.cluttergrains), 0)
        vbox.Add(row("k_max", self.kmax, "min visible", self.minvisible, "workers", self.workers), 0)
        vbox.Add(row("data folder", self.datadir, datadirbtn, self.keepdata), 0)
        h2 = wx.BoxSizer(wx.HORIZONTAL)
        h2.Add(trainbtn, 0, wx.ALL, 5)
        v2 = wx.BoxSizer(wx.VERTICAL)
        v2.Add(self.estimatetxt, 0, wx.EXPAND)
        v2.Add(self.spacetxt, 0, wx.EXPAND | wx.TOP, 3)
        h2.Add(v2, 1, wx.ALIGN_CENTER_VERTICAL | wx.ALL, 5)
        vbox.Add(h2, 0, wx.EXPAND)
        panel.SetSizer(vbox)

        self.timer = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, lambda _: self.refresh(keep_selection=True), self.timer)
        self.Bind(wx.EVT_CLOSE, self.OnClose)
        self.update_estimate(None)
        self.refresh()
        self.timer.Start(5000)
        self.Centre()

    def OnClose(self, event):
        self.timer.Stop()
        event.Skip()

    def estimate_space(self):
        """estimate of the training and free space of the data folder (None if invalid numbers)"""
        try:
            est = self.LIB.estimate(int(self.npatterns.GetValue()), int(self.nval.GetValue()),
                                    int(self.epochs.GetValue()))
        except (TypeError, ValueError):
            return None, None
        return est, self.LIB.check_space(str(self.datadir.GetValue()).strip(), est['bytes'])

    def update_estimate(self, _):
        est, space = self.estimate_space()
        if est is None:
            return
        txt = ("~%.0f GB of temporary training data, training ~%.1f h on GPU (+ simulation)"
               % (est['bytes'] / 1e9, est['train_s'] / 3600.))
        txt += (" - GPU: %s" % self.gpu) if self.gpu else " - NO GPU: training on CPU would take days, use a GPU computer"
        self.estimatetxt.SetLabel(txt)
        if space['ok']:
            self.spacetxt.SetLabel("data folder: %.0f GB free (%.0f GB needed)" % (space['free'] / 1e9,
                                                                                  space['needed'] / 1e9))
            self.spacetxt.SetForegroundColour(wx.Colour(0, 130, 0))
        else:
            self.spacetxt.SetLabel("WARNING: the data folder cannot contain the training data: %.1f GB free, "
                                   "%.0f GB needed (%s). Choose another data folder or fewer patterns."
                                   % (space['free'] / 1e9, space['needed'] / 1e9, space['folder']))
            self.spacetxt.SetForegroundColour(wx.Colour(210, 0, 0))
        self.spacetxt.Refresh()

    def OnEditDataDir(self, event):
        """data folder typed by the user: it does not follow the models folder any more"""
        self.datadir_follows = False
        self.update_estimate(None)
        event.Skip()

    def set_datadir(self, folder):
        self.datadir.ChangeValue(folder)     # no EVT_TEXT
        self.update_estimate(None)

    def OnSetModelsDir(self, _):
        folder = str(self.modelsdir.GetValue()).strip()
        if not folder:
            return
        if os.environ.get(self.LIB.ENV_DIR):
            wx.MessageBox("The models folder is set by the environment variable %s=%s: unset it to choose the "
                          "folder here." % (self.LIB.ENV_DIR, os.environ[self.LIB.ENV_DIR]), "INFO")
            self.modelsdir.ChangeValue(self.LIB.models_dir())
            return
        try:
            folder = self.LIB.set_models_dir(folder)
        except OSError as err:
            wx.MessageBox("Models folder not usable: %s" % err, "Error")
            self.modelsdir.ChangeValue(self.LIB.models_dir())
            return
        self.modelsdir.ChangeValue(folder)
        if self.datadir_follows:
            self.set_datadir(folder)
        self.board.sb.SetStatusText("hkl classifier models folder: %s" % folder)
        self.refresh()

    def OnBrowseModelsDir(self, _):
        dlg = wx.DirDialog(self, "Folder of the trained hkl classifier models", self.modelsdir.GetValue())
        if dlg.ShowModal() == wx.ID_OK:
            self.modelsdir.ChangeValue(dlg.GetPath())
            self.OnSetModelsDir(None)
        dlg.Destroy()

    def OnCalibFromData(self, _):
        for ctrl, v in zip(self.calibctrls, self.board.ml_geometry()['calib']):
            ctrl.SetValue("%g" % float(v))

    def set_lattice_fields(self, pct=0.):
        """min max fields = lattice of the material of the board (lengths x (1 -+ pct %))"""
        key, mdef = self.board.ml_material()
        self.lattice_material = key
        if mdef is None:
            return
        lat = [float(v) for v in mdef[1]]
        for k in range(6):
            f = pct / 100. if k < 3 else 0.
            self.latmin[k].SetValue("%.5g" % (lat[k] * (1 - f)))
            self.latmax[k].SetValue("%.5g" % (lat[k] * (1 + f)))

    def OnLatticePercent(self, _):
        try:
            pct = float(str(self.latpct.GetValue()).strip())
        except ValueError:
            wx.MessageBox("+-%: a number expected", "Error")
            return
        if not 0 <= pct < 50:
            wx.MessageBox("+-%: 0 <= value < 50 expected", "Error")
            return
        self.set_lattice_fields(pct)

    def training_lattice(self):
        """(lattice of the class table = middle of the ranges, lattice_range 6 (min, max) or None if min = max =
        lattice of the material). ValueError if invalid"""
        names = ('a', 'b', 'c', 'alpha', 'beta', 'gamma')
        rg = []
        for k in range(6):
            try:
                lo, hi = float(str(self.latmin[k].GetValue()).strip()), float(str(self.latmax[k].GetValue()).strip())
            except ValueError:
                raise ValueError("lattice %s: min and max numbers expected" % names[k])
            if lo > hi:
                raise ValueError("lattice %s: min > max" % names[k])
            if k < 3 and lo <= 0:
                raise ValueError("lattice %s: lengths must be > 0" % names[k])
            if k >= 3 and not 0 < lo <= hi < 180:
                raise ValueError("lattice %s: angles in ]0, 180[ deg expected" % names[k])
            rg.append([lo, hi])
        _, mdef = self.board.ml_material()
        nominal = [float(v) for v in mdef[1]]
        middle = [0.5 * (lo + hi) for lo, hi in rg]
        if all(abs(lo - v) <= 1e-4 * max(1., abs(v)) and abs(hi - v) <= 1e-4 * max(1., abs(v))
               for (lo, hi), v in zip(rg, nominal)):
            return nominal, None
        return middle, rg

    def training_calib(self):
        """5 calibration parameters of the training (ValueError if invalid)"""
        try:
            calib = [float(str(c.GetValue()).strip()) for c in self.calibctrls]
        except ValueError:
            raise ValueError("calibration: 5 numbers dd (mm), xcen, ycen (pixel), xbet, xgam (deg) expected")
        if calib[0] <= 0:
            raise ValueError("calibration: detector distance dd must be > 0")
        return calib

    def refresh(self, keep_selection=False):
        """update the board data line and the list of models"""
        board = self.board
        if not board:
            return
        key, mdef = board.ml_material()
        geo = board.ml_geometry()
        calib = geo['calib']
        self.datatxt.SetLabel("Data: material %s %s, detector %s, calib %s.   Model in use: %s"
                              % (key, list(mdef[1]) if mdef else "(unknown)", board.CCDLabel,
                                 ", ".join("%g" % v for v in calib), board.mlmodelfile))
        self.traintitle.SetLabel("Train a new model for %s (detector %s, calibration below; saved in the models "
                                 "folder)" % (key, board.CCDLabel))
        if key != self.lattice_material:      # material changed in the board
            self.set_lattice_fields()
        selected = self.selected_info()
        selfile = selected['file'] if (keep_selection and selected) else None
        try:
            infos = self.LIB.list_models()
        except Exception as err:   # noqa: BLE001
            infos = []
            print("hkl classifier library: %s" % err)
        if keep_selection and [(i['file'], _fmt_state(i), i.get('metrics', {}).get('top1')) for i in infos] == \
                [(i['file'], _fmt_state(i), i.get('metrics', {}).get('top1')) for i in self.infos]:
            return      # nothing changed (timer)

        def order(info):
            mis = self.LIB.geometry_mismatch(info, calib, board.CCDLabel)
            return (info.get('material') != key, not (mis and mis['ok']), mis['score'] if mis else 1e9,
                    info.get('name', ''))

        self.infos = sorted(infos, key=order)
        lc = self.listctrl
        lc.DeleteAllItems()
        for info in self.infos:
            g = info.get('geometry') or {}
            c = g.get('calib') or [float('nan')] * 5
            mis = self.LIB.geometry_mismatch(info, calib, board.CCDLabel)
            if mis is None:
                geotxt = "?"
            elif not mis['ccd']:
                geotxt = "other detector"
            else:
                geotxt = "%s %.1fmm %.0fpx" % ("ok" if mis['ok'] else "DIFFERENT", mis['dd'], mis['cen'])
            m = info.get('metrics') or {}
            rg = self.LIB.lattice_range(info)
            lp = info.get('latticeparameters')
            if rg is not None:
                lattxt = " ".join("%s %.4g-%.4g" % (n, lo, hi) for n, (lo, hi) in
                                  zip(('a', 'b', 'c', 'al', 'be', 'ga'), rg) if hi > lo) or "fixed"
            elif lp:
                lattxt = " ".join("%.4g" % float(v) for v in lp)
            else:
                lattxt = "?"
            vals = (info.get('name', ''), info.get('material', '?'), g.get('ccdlabel') or '?', "%.2f" % c[0],
                    "%.1f" % c[1], "%.1f" % c[2], "%.2f" % c[3], "%.2f" % c[4], geotxt, lattxt, _fmt_state(info),
                    "%.2f" % m['top1'] if 'top1' in m else "", "%.2f" % m['top5'] if 'top5' in m else "",
                    os.path.dirname(info['file']))
            idx = lc.InsertItem(lc.GetItemCount(), vals[0])
            for col, v in enumerate(vals[1:], start=1):
                lc.SetItem(idx, col, str(v))
            if info.get('material') == key and mis is not None and mis['ok'] and info['usable']:
                lc.SetItemBackgroundColour(idx, wx.Colour(200, 240, 200))
            elif info.get('material') != key:
                lc.SetItemTextColour(idx, wx.Colour(140, 140, 140))
            if info.get('state') == 'failed':
                lc.SetItemTextColour(idx, wx.Colour(200, 0, 0))
            if board.mlmodelfile and os.path.abspath(info['file']) == os.path.abspath(board.mlmodelfile):
                font = lc.GetItemFont(idx)
                font.SetWeight(wx.FONTWEIGHT_BOLD)
                lc.SetItemFont(idx, font)
            if selfile and info['file'] == selfile:
                lc.SetItemState(idx, wx.LIST_STATE_SELECTED, wx.LIST_STATE_SELECTED)

    def selected_info(self):
        idx = self.listctrl.GetFirstSelected()
        return self.infos[idx] if 0 <= idx < len(self.infos) else None

    def OnUse(self, _):
        info = self.selected_info()
        if info is None:
            wx.MessageBox("Select a model in the list", "INFO")
            return
        if not info['usable']:
            wx.MessageBox("The model %s has no checkpoint yet (state: %s)" % (info['name'], _fmt_state(info)), "INFO")
            return
        key, _ = self.board.ml_material()
        warn = []
        if info.get('material') != key:
            warn.append("the model is trained for %s, not %s" % (info.get('material'), key))
        mis = self.LIB.geometry_mismatch(info, self.board.ml_geometry()['calib'], self.board.CCDLabel)
        if mis is not None and not mis['ok']:
            warn.append("its detector geometry differs from the one of the data (%s, %.1f mm, %.0f px)"
                        % ("same detector" if mis['ccd'] else "other detector", mis['dd'], mis['cen']))
        if info.get('state') != 'done':
            warn.append("its training is not finished (%s)" % _fmt_state(info))
        if warn and wx.MessageBox("Use this model although\n- %s ?" % "\n- ".join(warn), "Warning",
                                  wx.YES_NO | wx.ICON_WARNING) != wx.YES:
            return
        self.board.set_ml_model(info['file'], auto=False)
        self.refresh()

    def OnBrowse(self, _):
        dlg = wx.FileDialog(self, "Choose a trained hkl classifier model", wildcard="pytorch model (*.pt)|*.pt",
                            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST)
        if dlg.ShowModal() == wx.ID_OK:
            self.board.set_ml_model(dlg.GetPath(), auto=False)
            self.refresh()
        dlg.Destroy()

    def OnDataDir(self, _):
        dlg = wx.DirDialog(self, "Folder of the temporary training data (several GB)", self.datadir.GetValue())
        if dlg.ShowModal() == wx.ID_OK:
            self.datadir.SetValue(dlg.GetPath())    # EVT_TEXT: no longer follows the models folder
        dlg.Destroy()

    def OnLog(self, _):
        info = self.selected_info()
        if info is None or not info.get('log'):
            wx.MessageBox("Select a model trained from the library (with a log file)", "INFO")
            return
        txt = self.LIB.tail(info['log'], 60)
        if info.get('error'):
            txt += "\nERROR: %s" % info['error']
        dlg = wx.Dialog(self, -1, "log: %s" % info['log'], size=(1000, 600),
                        style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER)
        tc = wx.TextCtrl(dlg, -1, txt, style=wx.TE_MULTILINE | wx.TE_READONLY | wx.HSCROLL)
        tc.SetFont(wx.Font(9, wx.FONTFAMILY_TELETYPE, wx.NORMAL, wx.NORMAL))
        tc.ShowPosition(tc.GetLastPosition())
        s = wx.BoxSizer(wx.VERTICAL)
        s.Add(tc, 1, wx.EXPAND | wx.ALL, 5)
        s.Add(dlg.CreateButtonSizer(wx.OK), 0, wx.EXPAND | wx.ALL, 5)
        dlg.SetSizer(s)
        dlg.ShowModal()
        dlg.Destroy()

    def OnStopTraining(self, _):
        info = self.selected_info()
        if info is None or info.get('state') not in self.LIB.RUNNING_STATES:
            wx.MessageBox("Select a running training job", "INFO")
            return
        if wx.MessageBox("Stop the training of %s (%s)?\nThe checkpoint of the last finished epoch is kept."
                         % (info['name'], _fmt_state(info)), "Stop training", wx.YES_NO) != wx.YES:
            return
        if not self.LIB.stop_training(info):
            wx.MessageBox("The job (pid %s) cannot be stopped from here (other computer?)" % info.get('pid'), "Error")
        wx.CallLater(1500, self.refresh)

    @staticmethod
    def _range(ctrl, cast, what):
        vals = [cast(v) for v in str(ctrl.GetValue()).replace(",", " ").split()]
        if len(vals) != 2 or vals[0] > vals[1]:
            raise ValueError("%s: 2 values min max expected" % what)
        return vals

    def OnTrain(self, _):
        board = self.board
        key, mdef = board.ml_material()
        if mdef is None:
            wx.MessageBox("Unknown material: %s" % key, "Error")
            return
        name = str(self.trainname.GetValue()).strip()
        if not name or any(ch in name for ch in "/\\ "):
            wx.MessageBox("Give a model name without space nor /", "Error")
            return
        try:
            clutter = str(self.clutter.GetValue()).strip()
            clutter = None if clutter in ("", "none") else clutter
            if clutter is not None and clutter not in board.dict_Materials:
                raise ValueError("unknown 2nd phase material %s" % clutter)
            if clutter == key:
                raise ValueError("the 2nd phase must differ from the material")
            params = dict(npatterns=int(self.npatterns.GetValue()), nval=int(self.nval.GetValue()),
                          epochs=int(self.epochs.GetValue()), grains=self._range(self.grains, int, "grains"),
                          emin=self._range(self.emin, float, "Emin range"),
                          emax=self._range(self.emaxrange, float, "Emax range"), clutter_material=clutter,
                          clutter_grains=self._range(self.cluttergrains, int, "2nd phase grains") if clutter else [0, 0],
                          k_max=int(self.kmax.GetValue()), min_visible=float(self.minvisible.GetValue()),
                          workers=int(self.workers.GetValue()), keep_data=bool(self.keepdata.GetValue()))
            if params['grains'][0] < 1:
                raise ValueError("at least 1 grain")
            calib = self.training_calib()
            lattice, latrange = self.training_lattice()
            params['lattice_range'] = latrange
        except ValueError as err:
            wx.MessageBox(str(err), "Error")
            return
        datadir = str(self.datadir.GetValue()).strip() or self.LIB.models_dir()
        est, space = self.estimate_space()
        if not space['ok']:
            wx.MessageBox("The data folder %s cannot contain the training data:\n%.1f GB free, %.0f GB needed.\n\n"
                          "Choose another data folder (a large disk, e.g. /tmp or /gpfs) or fewer patterns."
                          % (space['folder'], space['free'] / 1e9, space['needed'] / 1e9), "Warning: disk space",
                          wx.OK | wx.ICON_WARNING)
            return
        geo = board.ml_geometry()
        mis = self.LIB.geometry_mismatch({'geometry': {'calib': calib, 'ccdlabel': geo['ccdlabel']}},
                                         geo['calib'], board.CCDLabel)
        geometry = {'calib': calib, 'ccdlabel': geo['ccdlabel'], 'pixelsize': geo['pixelsize'],
                    'framedim': [int(v) for v in geo['framedim']] if geo['framedim'] is not None else None,
                    'kf_direction': geo['kf_direction']}
        lattxt = ("lattice %s" % ", ".join("%g-%g" % tuple(r) if r[1] > r[0] else "%g" % r[0] for r in latrange)
                  if latrange else "lattice %s" % list(mdef[1]))
        msg = ("Train a new hkl classifier model\n\n  %s for %s, %s\n  detector %s, calib %s\n  %d patterns, "
               "%d epochs, %d-%d grains, Emax %g-%g keV%s\n\n~%.0f GB of temporary data in %s, ~%.1f h on GPU.\n"
               "The job runs in background (it goes on if LaueTools is closed): follow it in this window."
               % (name, key, lattxt, geometry['ccdlabel'], geometry['calib'], params['npatterns'],
                  params['epochs'], params['grains'][0], params['grains'][1], params['emax'][0], params['emax'][1],
                  ", 2nd phase %s" % clutter if clutter else "", est['bytes'] / 1e9, datadir,
                  est['train_s'] / 3600.))
        msg += "\nModel saved in %s." % self.LIB.models_dir()
        if not mis['ok']:
            msg += ("\n\nWARNING: this calibration differs from the one of the data of the board (%.1f mm, %.0f px, "
                    "%.2f deg): the model will not be chosen automatically for these data." % (mis['dd'], mis['cen'],
                                                                                              mis['ang']))
        if wx.MessageBox(msg, "Train a new model", wx.OK | wx.CANCEL) != wx.OK:
            return
        try:
            info = self.LIB.start_training(name, key, [key, lattice, mdef[2]], geometry, params,
                                           data_dir=datadir,
                                           clutter_def=([clutter, list(board.dict_Materials[clutter][1]),
                                                         board.dict_Materials[clutter][2]] if clutter else None))
        except Exception as err:   # noqa: BLE001
            wx.MessageBox("Training not started: %s" % err, "Error")
            return
        # bookmark the data folder (None: follow the models folder)
        self.LIB.set_data_dir(None if os.path.abspath(datadir) == self.LIB.models_dir() else datadir)
        board.sb.SetStatusText("hkl classifier training started: %s (pid %s), log %s"
                               % (info['name'], info.get('pid'), info.get('log')))
        self.trainname.SetValue(self.LIB.default_name(key, geometry['calib'], geometry['ccdlabel']))
        self.refresh()


class ProposedSpotsPlotFrame(wx.Frame):
    """Laue pattern of the indexation board in the detector frame and in the gnomonic projection, with the spots
    proposed for spots set A (red circles)"""

    def __init__(self, board):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_wxagg import (FigureCanvasWxAgg as FigCanvas,
                                                       NavigationToolbar2WxAgg as NavigationToolbar)
        wx.Frame.__init__(self, board, -1, "proposed spots: %s" % board.DataPlot_filename, size=(1300, 680))
        self.board = board
        self.fig = Figure()
        self.canvas = FigCanvas(self, -1, self.fig)
        self.toolbar = NavigationToolbar(self.canvas)
        self.toolbar.Realize()
        self.labelschck = wx.CheckBox(self, -1, "show labels")
        self.labelschck.SetValue(True)
        self.labelschck.Bind(wx.EVT_CHECKBOX, lambda _: self.redraw())
        self.labelschck.SetToolTip('index of the spot in spots set A (+ hkl and score of the hkl classifier)')
        h = wx.BoxSizer(wx.HORIZONTAL)
        h.Add(self.toolbar, 1, wx.EXPAND)
        h.Add(self.labelschck, 0, wx.ALIGN_CENTER_VERTICAL | wx.ALL, 5)
        v = wx.BoxSizer(wx.VERTICAL)
        v.Add(self.canvas, 1, wx.EXPAND)
        v.Add(h, 0, wx.EXPAND)
        self.SetSizer(v)
        self.args = None

    def plot(self, absindices, positions, title, labels):
        """absindices: indices (in the whole peaks list) of the proposed spots, positions: their indices in the
        current spots set (spots set A values)"""
        self.args = (np.asarray(absindices, int), list(positions), title, dict(labels))
        self.redraw()

    def redraw(self):
        if self.args is None:
            return
        absidx, positions, title, labels = self.args
        board = self.board
        alldata = board.IndexationParameters["AllDataToIndex"]
        if "data_pixX" in alldata:
            X, Y = np.asarray(alldata["data_pixX"], float), np.asarray(alldata["data_pixY"], float)
        else:
            X, Y = (np.asarray(v, float) for v in board.dataXY_exp)
        tth = 2. * np.asarray(alldata["data_theta"], float)
        chi = np.asarray(alldata["data_chi"], float)
        from ..indexingImageMatching import ComputeGnomon_2
        gx, gy = ComputeGnomon_2((tth, chi))
        current = np.zeros(len(X), bool)
        current[np.asarray(board.current_exp_spot_index_list, int)] = True
        showlabels = self.labelschck.GetValue()

        self.fig.clear()
        axes = self.fig.subplots(1, 2)
        for ax, (u, v), name in ((axes[0], (X, Y), "detector frame (pixels)"),
                                 (axes[1], (gx, gy), "gnomonic projection")):
            if (~current).any():
                ax.scatter(u[~current], v[~current], s=6, c='0.75', label="indexed spots", zorder=1)
            ax.scatter(u[current], v[current], s=8, c='tab:blue', label="spots to index (%d)" % current.sum(),
                       zorder=2)
            if len(absidx):
                ax.scatter(u[absidx], v[absidx], s=140, facecolors='none', edgecolors='red', linewidths=1.6,
                           label="proposed spots (%d)" % len(absidx), zorder=3)
                if showlabels:
                    for a, p in zip(absidx, positions):
                        txt = str(p) + (" " + labels[p] if p in labels else "")
                        ax.annotate(txt, (u[a], v[a]), xytext=(6, 5), textcoords='offset points', color='red',
                                    fontsize=8, zorder=4)
            ax.set_title(name)
            ax.set_aspect('equal', adjustable='datalim')
            ax.legend(loc='upper right', fontsize=8)
        axes[0].set_xlabel("X (pixel)")
        axes[0].set_ylabel("Y (pixel)")
        if board.framedim is not None:
            axes[0].set_xlim(0, board.framedim[1])
            axes[0].set_ylim(board.framedim[0], 0)     # image convention: Y downwards
        else:
            axes[0].invert_yaxis()
        axes[1].set_xlabel("gnomonic X")
        axes[1].set_ylabel("gnomonic Y")
        self.fig.suptitle("%s: %d proposed spots for spots set A   (%s)" % (title, len(absidx),
                                                                         os.path.basename(board.DataPlot_filename)))
        self.fig.tight_layout()
        self.canvas.draw()


class HKLClassifierQueryFrame(wx.Frame, listmix.ColumnSorterMixin):
    """hkl classes recognised by the hkl classifier (ML) for the first spots of the indexation board,
    in a table sortable by clicking on the column headers. Selected spots can be written in spots set A."""

    columns = (("spot set index", 70), ("exp. spot index", 70), ("hkl class", 80), ("score", 60),
               ("|h|+|k|+|l|", 60), ("in LUT", 50), ("hkl #2", 80), ("score #2", 60), ("hkl #3", 80),
               ("score #3", 60), ("psi (deg)", 60), ("2theta", 70), ("chi", 70), ("intensity", 80),
               ("queried", 55))

    def __init__(self, board):
        wx.Frame.__init__(self, board, -1, "hkl classifier query: %s" % board.DataPlot_filename, size=(1150, 650))
        self.board = board
        panel = wx.Panel(self)
        nbmax = max(1, len(board.current_exp_spot_index_list))
        nbtxt = wx.StaticText(panel, -1, "nb of spots")
        self.nbspots = wx.SpinCtrl(panel, -1, str(min(100, nbmax)), size=(80, -1), min=1, max=nbmax)
        querybtn = wx.Button(panel, -1, "Query")
        self.modeltxt = wx.StaticText(panel, -1, "")
        self.listctrl = wx.ListCtrl(panel, -1, style=wx.LC_REPORT | wx.LC_HRULES | wx.LC_VRULES)
        for k, (name, width) in enumerate(self.columns):
            self.listctrl.InsertColumn(k, name, width=width)
        self.itemDataMap = {}
        listmix.ColumnSorterMixin.__init__(self, len(self.columns))
        setAbtn = wx.Button(panel, -1, "Selected spots -> spots set A")
        selbtn = wx.Button(panel, -1, "Select score >=")
        self.minscore = wx.TextCtrl(panel, -1, "0.4", size=(50, -1))
        closebtn = wx.Button(panel, -1, "Close")
        self.infotxt = wx.StaticText(panel, -1, "")

        querybtn.Bind(wx.EVT_BUTTON, self.OnQuery)
        setAbtn.Bind(wx.EVT_BUTTON, self.OnSetA)
        selbtn.Bind(wx.EVT_BUTTON, self.OnSelectScore)
        closebtn.Bind(wx.EVT_BUTTON, lambda _: self.Close())

        nbtip = ('Number of the first spots of the current spots set (not yet indexed spots, as in spots set A) whose '
                 'hkl class is shown. All the spots of the pattern are used as neighbours.')
        nbtxt.SetToolTipString(nbtip)
        self.nbspots.SetToolTipString(nbtip)
        self.listctrl.SetToolTipString('"spot set index" is the index to write in spots set A (position among the not '
                 'yet indexed spots), "exp. spot index" the one of the peaks list. score: softmax probability of the '
                 'hkl class (canonical hkl, up to the crystal symmetry). "in LUT": hkl class in the angular LUT of '
                 'LUT Nmax. Not queried spots have a neighbourhood not fully on the detector. '
                 'Click on a column header to sort.')
        setAbtn.SetToolTipString('Write the selected spots (ctrl/shift click for several) in spots set A of the '
                 'indexation board and uncheck spots set B')
        selbtn.SetToolTipString('Select the spots of hkl class score >= this value whose hkl is in the angular LUT')

        h1 = wx.BoxSizer(wx.HORIZONTAL)
        h1.Add(nbtxt, 0, wx.ALIGN_CENTER_VERTICAL | wx.ALL, 5)
        h1.Add(self.nbspots, 0, wx.ALL, 5)
        h1.Add(querybtn, 0, wx.ALL, 5)
        h1.Add(self.modeltxt, 0, wx.ALIGN_CENTER_VERTICAL | wx.ALL, 5)
        h2 = wx.BoxSizer(wx.HORIZONTAL)
        h2.Add(selbtn, 0, wx.ALL, 5)
        h2.Add(self.minscore, 0, wx.ALIGN_CENTER_VERTICAL | wx.ALL, 5)
        h2.Add(setAbtn, 0, wx.ALL, 5)
        h2.AddStretchSpacer(1)
        h2.Add(closebtn, 0, wx.ALL, 5)
        vbox = wx.BoxSizer(wx.VERTICAL)
        vbox.Add(h1, 0, wx.EXPAND)
        vbox.Add(self.listctrl, 1, wx.EXPAND | wx.ALL, 5)
        vbox.Add(self.infotxt, 0, wx.EXPAND | wx.ALL, 5)
        vbox.Add(h2, 0, wx.EXPAND)
        panel.SetSizer(vbox)
        self.modeltxt.SetLabel("model: %s" % board.mlmodelfile)
        self.Centre()
        wx.CallAfter(self.OnQuery, None)

    def GetListCtrl(self):
        """for ColumnSorterMixin"""
        return self.listctrl

    def OnQuery(self, _):
        """run the classifier and fill the table"""
        self.modeltxt.SetLabel("model: %s" % self.board.mlmodelfile)
        wx.BeginBusyCursor()
        try:
            rows, info = self.board.query_hkl_classifier(int(self.nbspots.GetValue()))
        except Exception as err:
            wx.MessageBox("hkl classifier failed: %s" % err, "Error")
            return
        finally:
            wx.EndBusyCursor()
        lc = self.listctrl
        lc.DeleteAllItems()
        self.itemDataMap = {}
        for key, row in enumerate(rows):
            idx = lc.InsertItem(lc.GetItemCount(), str(row[0]))
            for col, val in enumerate(row[1:], start=1):
                lc.SetItem(idx, col, str(val))
            lc.SetItemData(idx, key)
            self.itemDataMap[key] = row
        self.infotxt.SetLabel(info)
        print("hkl classifier query: " + info)

    def selected_positions(self):
        lc, pos, idx = self.listctrl, [], -1
        while True:
            idx = lc.GetNextItem(idx, wx.LIST_NEXT_ALL, wx.LIST_STATE_SELECTED)
            if idx == -1:
                return pos
            pos.append(self.itemDataMap[lc.GetItemData(idx)][0])

    def OnSelectScore(self, _):
        """select the spots of score >= min score whose hkl class is in the LUT"""
        try:
            smin = float(self.minscore.GetValue())
        except ValueError:
            wx.MessageBox("min. score must be a number", "Error")
            return
        lc, nb = self.listctrl, 0
        for idx in range(lc.GetItemCount()):
            row = self.itemDataMap[lc.GetItemData(idx)]
            sel = row[3] >= smin and row[5] == "yes"
            nb += sel
            lc.SetItemState(idx, wx.LIST_STATE_SELECTED if sel else 0, wx.LIST_STATE_SELECTED)
        self.infotxt.SetLabel("%d spots selected (score >= %s and hkl in LUT)" % (nb, smin))

    def OnSetA(self, _):
        """write the selected spots in spots set A of the indexation board"""
        pos = sorted(self.selected_positions())
        if len(pos) < 2:
            wx.MessageBox("Select at least 2 spots (ctrl/shift click)", "INFO")
            return
        board = self.board
        if not board:
            return
        rows = {row[0]: row for row in self.itemDataMap.values()}
        labels = {p: "[%s] %.2f" % (rows[p][2], rows[p][3]) for p in pos if p in rows and rows[p][4] >= 0}
        board.set_spots_set_A(pos, 'mlquery', labels)
        board.sb.SetStatusText("Spots set A = %d spots selected in the hkl classifier query" % len(pos))


class _GaugeProxy:
    """gauge updated from a background thread: calls done in the GUI thread (wx.CallAfter)"""

    def __init__(self, gauge):
        self._gauge = gauge

    def SetValue(self, value):
        wx.CallAfter(self._gauge.SetValue, int(value))

    def SetRange(self, value):
        wx.CallAfter(self._gauge.SetRange, int(value))

    def __getattr__(self, attr):
        return getattr(self._gauge, attr)


if __name__ == "__main__":
    filename = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Examples', 'Ge', 'dat_Ge0001.cor')

    (Current_peak_data,
        data_theta,
        data_chi,
        data_pixX,
        data_pixY,
        data_I,
        calib,
        CCDCalibDict,
    ) = IOLT.readfile_cor(filename, output_CCDparamsdict=True)

    indexation_parameters = {}
    indexation_parameters["kf_direction"] = "Z>0"
    indexation_parameters["DataPlot_filename"] = filename
    indexation_parameters["dict_Materials"] = DictLT.dict_Materials
    indexation_parameters["DataToIndex"] = {}
    indexation_parameters["DataToIndex"]["data_theta"] = data_theta
    indexation_parameters["DataToIndex"]["data_chi"] = data_chi
    indexation_parameters["DataToIndex"]["dataXY"] = data_pixX, data_pixY
    indexation_parameters["DataToIndex"]["data_I"] = data_I
    indexation_parameters["DataToIndex"]["current_exp_spot_index_list"] = np.arange(len(data_theta))
    indexation_parameters["DataToIndex"]["ClassicalIndexation_Tabledist"] = None
    indexation_parameters["current_processedgrain"] = 0
    indexation_parameters["dict_Rot"] = DictLT.dict_Rot
    indexation_parameters["index_foundgrain"] = 0
    indexation_parameters["detectordiameter"] = 165.0
    indexation_parameters["pixelsize"] = 165.0 / 2048
    indexation_parameters["dim"] = (2048, 2048)
    indexation_parameters["detectorparameters"] = calib
    indexation_parameters["CCDLabel"] = "MARCCD165"

    indexation_parameters["mainAppframe"] = None

    StorageDict = {}
    StorageDict["mat_store_ind"] = 0
    StorageDict["Matrix_Store"] = []
    StorageDict["dict_Rot"] = DictLT.dict_Rot
    StorageDict["dict_Materials"] = DictLT.dict_Materials

    AIGUIApp = wx.App()
    AIGUIframe = DistanceScreeningIndexationBoard(None,
                                                    -1,
                                                    indexation_parameters,
                                                    "test automatic indexation",
                                                    StorageDict=StorageDict,
                                                    DataSetObject=None)
    AIGUIframe.Show()
    AIGUIApp.MainLoop()
