#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Saving of lists of matplotlib figures (png files or one pdf)."""
__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'


import os, sys

import matplotlib.backends.backend_pdf as mplpdf


def save(figs, name, ext, directory="" ,verbose=1):
    
    """Save figures.

    figs: list of matplotlib Figure; name: str; ext: 'png' (files {name}_000.png, ...) or 'pdf' (one file
    {name}.pdf); directory: str; verbose: print the file names."""
    filename = os.path.join(directory, name)
    
    if ext == "png":
        
        saveas_png(figs, filename)
                   
        print_msg("Saved figures to '{}_xxx.png' files.".format(name), verbose)
        
    elif ext == "pdf":
        
        saveas_pdf(figs, filename)
                          
        print_msg("Saved figures to file '{}.pdf'.".format(name), verbose)
        
    else:
        
        sys.exit("Required file format '{}' is not available in saveFigure!".format(format)) 

def saveas_png(figs, name):
    
    """save each figure of figs (list) as {name}_{i:03d}.png"""
    for i, fig in enumerate(figs):
        
        fig.savefig("{}_{:03d}.png".format(name, i))

def saveas_pdf(figs, name):
    
    """save the figures of figs (list) as pages of {name}.pdf"""
    pdf = mplpdf.PdfPages(name+".pdf")

    for fig in figs: ## will open an empty extra figure :(
        pdf.savefig( fig )
    
    pdf.close()


#handle printing and verbosity 
def print_msg(msg, verbose):
    
    """print msg if verbose"""
    if verbose:
        
        print(msg)
        
        
        
    
    
    
    
    
    
    
    
