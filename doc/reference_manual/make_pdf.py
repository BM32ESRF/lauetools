#!/usr/bin/python3
"""fodt -> PDF with LibreOffice: inserts and updates the table of contents and the alphabetical index (system python, uno)"""
import subprocess, sys, time, tempfile, os
from pathlib import Path
import uno
from com.sun.star.beans import PropertyValue


def pv(n, v):
    p = PropertyValue(); p.Name = n; p.Value = v
    return p


src, dst = [Path(a).resolve() for a in sys.argv[1:3]]
prof = tempfile.mkdtemp()
pipe = 'ltman%d' % os.getpid()
so = subprocess.Popen(['soffice', f'-env:UserInstallation=file://{prof}', '--headless', '--norestore', '--nologo', f'--accept=pipe,name={pipe};urp;'])
try:
    ctx = uno.getComponentContext()
    res = ctx.ServiceManager.createInstanceWithContext('com.sun.star.bridge.UnoUrlResolver', ctx)
    for _ in range(90):
        try:
            c = res.resolve(f'uno:pipe,name={pipe};urp;StarOffice.ComponentContext'); break
        except Exception:
            time.sleep(1)
    desk = c.ServiceManager.createInstanceWithContext('com.sun.star.frame.Desktop', c)
    doc = desk.loadComponentFromURL(src.as_uri(), '_blank', 0, (pv('Hidden', True),))

    def place(marker, service, props):
        s = doc.createSearchDescriptor(); s.SearchString = marker
        r = doc.findFirst(s)
        ix = doc.createInstance(service)
        for k, v in props.items():
            ix.setPropertyValue(k, v)
        r.String = ''
        r.Text.insertTextContent(r, ix, False)
        return ix
    place('@@TOC@@', 'com.sun.star.text.ContentIndex', {'CreateFromOutline': True, 'Level': 2, 'Title': 'Contents'})
    ai = place('@@INDEX@@', 'com.sun.star.text.DocumentIndex', {'Title': 'Index', 'UseCombinedEntries': True, 'IsCaseSensitive': False, 'UsePP': False, 'UseAlphabeticalSeparators': True})
    tc = ai.TextColumns; tc.setColumnCount(2); tc.AutomaticDistance = 800; ai.TextColumns = tc
    styles = doc.StyleFamilies.getByName('ParagraphStyles')
    for n, size in (('Contents 1', 10.5), ('Contents 2', 9), ('Index 1', 8.5), ('Index Separator', 10), ('Contents Heading', 20), ('Index Heading', 20)):
        if styles.hasByName(n):
            st = styles.getByName(n); st.CharHeight = size; st.CharFontName = 'Liberation Sans'
            st.ParaBottomMargin = 40 if size < 11 else 500; st.ParaTopMargin = 120 if n == 'Contents 1' else 0
            st.CharWeight = 150.0 if n in ('Contents 1', 'Contents Heading', 'Index Heading', 'Index Separator') else 100.0
    for _ in range(2):
        ii = doc.DocumentIndexes
        for k in range(ii.Count):
            ii.getByIndex(k).update()
        doc.refresh()
    fd = (pv('ExportBookmarks', True), pv('SelectPdfVersion', 0), pv('UseLosslessCompression', True))
    doc.storeToURL(dst.as_uri(), (pv('FilterName', 'writer_pdf_Export'), pv('FilterData', uno.Any('[]com.sun.star.beans.PropertyValue', fd))))
    print('pages', doc.CurrentController.PageCount)
    doc.close(True)
finally:
    so.terminate()
