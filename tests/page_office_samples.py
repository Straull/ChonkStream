#!/usr/bin/env python3
"""page_office_samples.py DIR - writes the sample files of tests/test_page_office.py, honest and hostile. All texts are invented for
these tests. Python standard library only."""
import io, os, struct, sys, zipfile, zlib
OUT = sys.argv[1] if len(sys.argv) > 1 else "samples"
W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
NSW = W + ' xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" xmlns:v="urn:schemas-microsoft-com:vml" xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture" xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"'
S = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
RT = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
H = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
def rels(l): return H + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + "".join('<Relationship Id="%s" Type="%s%s" Target="%s"%s/>' % (i, RT, t, to, ' TargetMode="External"' if ext else "") for i, t, to, ext in l) + "</Relationships>"
def types(main, part): return H + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="xml" ContentType="application/xml"/><Override PartName="/%s" ContentType="%s"/></Types>' % (part, main)
CT = {"docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml", "docm": "application/vnd.ms-word.document.macroEnabled.main+xml",
      "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml", "xlsb": "application/vnd.ms-excel.sheet.binary.macroEnabled.main",
      "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"}
def save(name, data): open(os.path.join(OUT, name), "wb").write(data)
def pack(parts, method=zipfile.ZIP_DEFLATED):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", method) as z:
        for n, d in parts: z.writestr(n, d)
    return b.getvalue()
def docx(body, extra=(), rl=(), kind="docx", raw=None):
    doc = raw if raw is not None else H + "<w:document %s><w:body>%s<w:sectPr/></w:body></w:document>" % (NSW, body)
    return [("[Content_Types].xml", types(CT[kind], "word/document.xml")), ("_rels/.rels", rels([("rId1", "officeDocument", "word/document.xml", 0)])),
            ("word/document.xml", doc), ("word/_rels/document.xml.rels", rels(rl))] + list(extra)
def p(t="", pr="", raw=""): return "<w:p>%s%s%s</w:p>" % ("<w:pPr>%s</w:pPr>" % pr if pr else "", '<w:r><w:t xml:space="preserve">%s</w:t></w:r>' % t if t else "", raw)
def r(t, pr=""): return '<w:r>%s<w:t xml:space="preserve">%s</w:t></w:r>' % ("<w:rPr>%s</w:rPr>" % pr if pr else "", t)
def num(i, l=0): return '<w:numPr><w:ilvl w:val="%d"/><w:numId w:val="%d"/></w:numPr>' % (l, i)
STYLES = H + "<w:styles %s>" % W + """<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>
<w:style w:type="paragraph" w:styleId="Titre"><w:name w:val="Title"/><w:basedOn w:val="Normal"/></w:style>
<w:style w:type="paragraph" w:styleId="Titre1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:pPr><w:numPr><w:numId w:val="3"/></w:numPr><w:outlineLvl w:val="0"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Titre2"><w:name w:val="heading 2"/><w:basedOn w:val="Titre1"/><w:pPr><w:numPr><w:ilvl w:val="1"/></w:numPr><w:outlineLvl w:val="1"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Mine"><w:name w:val="My heading"/><w:basedOn w:val="Titre2"/></w:style>
<w:style w:type="paragraph" w:styleId="A"><w:name w:val="circle a"/><w:basedOn w:val="B"/></w:style><w:style w:type="paragraph" w:styleId="B"><w:name w:val="circle b"/><w:basedOn w:val="A"/></w:style>
<w:style w:type="character" w:styleId="Ghost"><w:name w:val="ghost"/><w:rPr><w:vanish/></w:rPr></w:style></w:styles>"""
def lvl(i, fmt, text, start=1, more=""): return '<w:lvl w:ilvl="%d"><w:start w:val="%d"/><w:numFmt w:val="%s"/>%s<w:lvlText w:val="%s"/></w:lvl>' % (i, start, fmt, more, text)
NUMBERING = H + "<w:numbering %s>" % W + '<w:abstractNum w:abstractNumId="0">' + lvl(0, "decimal", "%1.") + lvl(1, "lowerLetter", "%2)") + lvl(2, "lowerRoman", "%3.") + "</w:abstractNum>" + \
    '<w:abstractNum w:abstractNumId="1">' + lvl(0, "bullet", "\uf0b7") + lvl(1, "bullet", "o") + "</w:abstractNum>" + \
    '<w:abstractNum w:abstractNumId="2">' + lvl(0, "upperRoman", "%1", 1, '<w:pStyle w:val="Titre1"/>') + lvl(1, "decimal", "%1.%2", 1, '<w:isLgl/><w:pStyle w:val="Titre2"/>') + "</w:abstractNum>" + \
    '<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num><w:num w:numId="2"><w:abstractNumId w:val="1"/></w:num><w:num w:numId="3"><w:abstractNumId w:val="2"/></w:num>' \
    '<w:num w:numId="4"><w:abstractNumId w:val="0"/><w:lvlOverride w:ilvl="0"><w:startOverride w:val="7"/></w:lvlOverride></w:num></w:numbering>'
FOOT = H + '<w:footnotes %s><w:footnote w:type="separator" w:id="-1"><w:p><w:r><w:separator/></w:r></w:p></w:footnote><w:footnote w:id="2">%s</w:footnote><w:footnote w:id="5">%s</w:footnote></w:footnotes>' % (W, p("The first note."), p("Note in a table."))
ENDN = H + '<w:endnotes %s><w:endnote w:id="1">%s</w:endnote></w:endnotes>' % (W, p("An end note."))
def fref(i, k="footnote"): return '<w:r><w:%sReference w:id="%d"/></w:r>' % (k, i)
def tc(inner, pr=""): return "<w:tc>%s%s</w:tc>" % ("<w:tcPr>%s</w:tcPr>" % pr if pr else "", inner)
def tr(*c, pr=""): return "<w:tr>%s%s</w:tr>" % ("<w:trPr>%s</w:trPr>" % pr if pr else "", "".join(c))
BASE_X = [("word/styles.xml", STYLES), ("word/numbering.xml", NUMBERING), ("word/footnotes.xml", FOOT), ("word/endnotes.xml", ENDN)]
BASE_R = [("s", "styles", "styles.xml", 0), ("n", "numbering", "numbering.xml", 0), ("f", "footnotes", "footnotes.xml", 0), ("e", "endnotes", "/word/endnotes.xml", 0)]
sty = lambda s: '<w:pStyle w:val="%s"/>' % s
BASIC = p("Garden plan", sty("Titre")) + p("Soil &amp; water", sty("Titre1")) + p("Beds", sty("Titre2")) + p("Paths", sty("Mine")) + p("Plants", sty("Titre1")) + p("Trees", sty("Titre2")) + \
    p("Caf\u00e9 \u2014 \u65e5\u672c \U0001F331", "", fref(2) + r(" and more") + fref(1, "endnote")) + \
    p("dig", num(1)) + p("sow", num(1)) + p("beans", num(1, 1)) + p("peas", num(1, 1)) + p("water", num(1)) + p("again", num(4)) + p("spade", num(2)) + p("small one", num(2, 1)) + p("not in a list", num(0)) + \
    p("Tab", "", "<w:r><w:tab/></w:r>" + r("here") + "<w:r><w:br/></w:r>" + r("next line")) + p("") + p("Loop style", sty("A")) + \
    "<w:tbl><w:tblPr/><w:tblGrid/>" + tr(tc(p("Bed")), tc(p("Area"))) + tr(tc(p("North | east")), tc(p("12") + p("m2", "", fref(5)))) + tr(tc(p("Total 20"), '<w:gridSpan w:val="2"/>')) + tr(tc(p("A"), '<w:vMerge w:val="restart"/>'), tc(p("1"))) + tr(tc(p(), "<w:vMerge/>"), tc(p("2"))) + "</w:tbl>" + p("The end.")
def build():
    save("basic.docx", pack(docx(BASIC, BASE_X, BASE_R)))
    raw = dict(docx(BASIC))["word/document.xml"]
    odd = raw.replace("<w:", "<ns0:").replace("</w:", "</ns0:").replace(" w:", " ns0:").replace("xmlns:w=", "xmlns:ns0=").replace("http://schemas.openxmlformats.org/wordprocessingml/2006/main", "http://purl.oclc.org/ooxml/wordprocessingml/main")
    save("strict_utf16.docx", pack(docx("", BASE_X, BASE_R, raw=odd.replace("UTF-8", "UTF-16").encode("utf-16"))))
    dele = lambda t: '<w:del w:id="1" w:author="x"><w:r><w:delText>%s</w:delText></w:r></w:del>' % t
    ins = lambda t: '<w:ins w:id="2" w:author="x">%s</w:ins>' % r(t)
    save("tracked.docx", pack(docx(p("The rent is ", "", dele("900") + ins("950") + r(" euros.")) + p("Joined", "<w:rPr><w:del w:id='4'/></w:rPr>") + p(" line.") +
        '<w:p>%s</w:p>' % ('<w:moveFrom w:id="5">%s</w:moveFrom>' % r("moved text")) + p("", "", '<w:moveTo w:id="6">%s</w:moveTo>' % r("moved text")) +
        "<w:tbl>" + tr(tc(p("kept")), tc(p("row"))) + tr(tc(p("gone")), tc(p("row")), pr='<w:del w:id="7"/>') + "</w:tbl>")))
    txbx = lambda t: "<w:txbxContent>%s</w:txbxContent>" % p(t)
    box = "<w:r><mc:AlternateContent><mc:Choice Requires='wps'><w:drawing><wp:inline><a:graphic><a:graphicData><wps:wsp><wps:txbx>%s</wps:txbx></wps:wsp></a:graphicData></a:graphic></wp:inline></w:drawing></mc:Choice><mc:Fallback><w:pict><v:shape><v:textbox>%s</v:textbox></v:shape></w:pict></mc:Fallback></mc:AlternateContent></w:r>" % (txbx("Boxed words"), txbx("Boxed words"))
    pic = '<w:r><w:drawing><wp:inline><wp:docPr id="1" name="x" descr="A red gate"/><a:graphic><a:graphicData><pic:pic><pic:blipFill><a:blip r:link="ext1"/></pic:blipFill></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>'
    chart = '<w:r><w:drawing><wp:inline><a:graphic><a:graphicData><c:chart r:id="c1"/></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>'
    f = lambda t: '<w:r><w:fldChar w:fldCharType="%s"/></w:r>' % t
    field = f("begin") + '<w:r><w:instrText>HYPERLINK "http://127.0.0.1:9/secret"</w:instrText></w:r>' + f("separate") + r("shown result") + f("end")
    chk = '<w:r><w:fldChar w:fldCharType="begin"><w:ffData><w:checkBox><w:default w:val="0"/><w:checked/></w:checkBox></w:ffData></w:fldChar></w:r>' + f("end") + r(" agreed")
    mt = lambda t: "<m:r><m:t>%s</m:t></m:r>" % t
    eq = "<m:oMath>" + mt("y=") + "<m:f><m:num>%s</m:num><m:den>%s</m:den></m:f>" % (mt("a+b"), mt("2")) + "<m:sSup><m:e>%s</m:e><m:sup>%s</m:sup></m:sSup>" % (mt("x"), mt("10")) + "<m:rad><m:radPr/><m:deg/><m:e>%s</m:e></m:rad></m:oMath>" % mt("z")
    body = p("Visible", "", r(" secret words", "<w:vanish/>") + r(" ghost", '<w:rStyle w:val="Ghost"/>') + r(" tail")) + p("Old ", "", r("price", "<w:strike/>") + r(" new")) + \
        p("See ", "", '<w:hyperlink r:id="h1">%s</w:hyperlink>' % r("our site") + "<w:commentRangeStart w:id='0'/>") + p("Gate: ", "", pic) + p("", "", chart) + p("Before the box", "", box) + p("After the box") + \
        p("Field: ", "", field) + p("", "", chk) + p("Law: ", "", eq) + p("zero\u200bwidth\U000E0041 \u202eturned") + p("", "", '<w:r><w:sym w:font="Wingdings" w:char="F0FE"/></w:r>' + r(" done ") + '<w:r><w:sym w:font="Webdings" w:char="F021"/></w:r>') + \
        "<w:tbl>" + tr(tc(p("a framed paragraph") + p("and a second"))) + "</w:tbl>" + "<w:tbl>" + tr(tc(p("outer")), tc("<w:tbl>" + tr(tc(p("in 1")), tc(p("in 2"))) + tr(tc(p("in 3")), tc(p("in 4"))) + "</w:tbl>" + p())) + "</w:tbl>" + \
        "<w:sdt><w:sdtPr><w:alias w:val='x'/></w:sdtPr><w:sdtContent>%s</w:sdtContent></w:sdt>" % p("In a form field")
    save("extras.docm", pack(docx(body, [("word/styles.xml", STYLES), ("word/vbaProject.bin", b"\xd0\xcf\x11\xe0macro"), ("word/embeddings/table.xlsx", b"PK"), ("word/header1.xml", H + "<w:hdr %s>%s</w:hdr>" % (W, p("CONFIDENTIAL"))),
        ("word/comments.xml", H + "<w:comments %s><w:comment w:id='0'>%s</w:comment><w:comment w:id='1'>%s</w:comment></w:comments>" % (W, p("why?"), p("because")))],
        [("s", "styles", "styles.xml", 0), ("h", "header", "header1.xml", 0), ("co", "comments", "comments.xml", 0), ("h1", "hyperlink", "http://127.0.0.1:9/link", 1), ("ext1", "image", "http://127.0.0.1:9/tracker.png", 1)], "docm")))
    # ---- workbooks
    fm = ['', 'yyyy\\-mm\\-dd', 'dd/mm/yyyy hh:mm', '[h]:mm', '0.0%', '#,##0.00\\ "\u20ac"', '[$$-409]#,##0.00', '00000', '0" kg"', '#,##0,"k"', '"Yes";;"No"', ';;;', '[Red]#,##0;(#,##0)', 'hh:mm', '_-* #,##0 "€"_-;-* #,##0 "€"_-;_-* "-"?? "€"_-', '0;-0;"-"',
          'yyyy\\-mm\\-dd', '0"h"00', '000\\-00\\-0000', '0#" "##" "##" "##" "##', '(###) ###\\-####', '0.0" m "0', '#,##0" pcs"', '# ##0" \u20ac"', '000 000']
    styles = H + "<styleSheet %s><numFmts>%s</numFmts><cellStyleXfs><xf numFmtId='14'/></cellStyleXfs><cellXfs>%s</cellXfs></styleSheet>" % (S, "".join('<numFmt numFmtId="%d" formatCode="%s"/>' % (163 + i, x.replace("&", "&amp;").replace('"', "&quot;")) for i, x in enumerate(fm) if i),
        '<xf numFmtId="0"/>' + "".join('<xf numFmtId="%d"/>' % (163 + i) for i in range(1, len(fm))) + '<xf numFmtId="14"/>')
    def book(sheets, extra=(), wbpr="", shared=None, more="", kind="xlsx"):
        rl = [("rId%d" % (i + 1), "worksheet", "worksheets/sheet%d.xml" % (i + 1), 0) for i in range(len(sheets))] + [("st", "styles", "styles.xml", 0)] + ([("ss", "sharedStrings", "sharedStrings.xml", 0)] if shared else [])
        wb = H + "<workbook %s>%s<sheets>%s</sheets>%s</workbook>" % (S, wbpr, "".join('<sheet name="%s" sheetId="%d" %s r:id="rId%d"/>' % (n, i + 1, 'state="%s"' % st if st else "", i + 1) for i, (n, st, _) in enumerate(sheets)), more)
        return [("[Content_Types].xml", types(CT[kind], "xl/workbook.xml")), ("_rels/.rels", rels([("rId1", "officeDocument", "xl/workbook.xml", 0)])), ("xl/workbook.xml", wb), ("xl/_rels/workbook.xml.rels", rels(rl)), ("xl/styles.xml", styles)] + \
            ([("xl/sharedStrings.xml", shared)] if shared else []) + [("xl/worksheets/sheet%d.xml" % (i + 1), H + "<worksheet %s>%s</worksheet>" % (S, x)) for i, (_, _, x) in enumerate(sheets)] + list(extra)
    c = lambda ref, v, s=0, t="", f=None: '<c r="%s"%s%s>%s%s</c>' % (ref, ' s="%d"' % s if s else "", ' t="%s"' % t if t else "", "<f>%s</f>" % f if f else "", "<v>%s</v>" % v if v is not None else "")
    row = lambda n, *cs, a="": '<row r="%d"%s>%s</row>' % (n, " " + a if a else "", "".join(cs))
    ss = H + "<sst %s><si><t>Item</t></si><si><r><t>Price </t></r><r><rPr><b/></rPr><t>each</t></r><rPh sb='0' eb='1'><t>FURI</t></rPh></si><si><t>two&#10;lines | bar_x000D_</t></si></sst>" % S
    data = row(1, c("A1", 0, t="s"), c("B1", 1, t="s"), c("D1", 2, t="s")) + row(2, c("A2", 45366, 1), c("B2", "45366.604166666664", 2), c("C2", "1.5", 3), c("D2", "0.125", 4)) + \
        row(3, c("A3", "1234.5", 5), c("B3", "-9.99", 6), c("C3", 1234, 7), c("D3", 12, 8), c("E3", 1234567, 9)) + row(4, c("A4", 1, 10), c("B4", 7, 11), c("C4", -1500, 12), c("D4", "0.30000000000000004"), c("E4", 59, 1), c("F4", 60, 1), c("G4", 61, 1), c("H4", "0.5", 13)) + \
        row(5, c("A5", 1, t="b"), c("B5", "#REF!", t="e"), '<c r="C5" t="inlineStr"><is><t>typed in</t></is></c>', c("D5", 42, f="SUM(A1:A3)"), c("E5", None, f="NOW()"), c("F5", "", t="str", f='""'), c("G5", "joined", t="str", f="A&amp;B")) + \
        '<row r="7"><c r="A7"><f t="shared" ref="A7:A8" si="0">B7*2</f></c></row><row r="8"><c r="A8"><f t="shared" si="0"/></c><c><v>8</v></c><c r="XFD8" s="16"><v>1</v></c></row>'
    save("values.xlsx", pack(book([("Prices", "", "<sheetData>%s</sheetData><mergeCells count='1'><mergeCell ref='B1:C1'/></mergeCells>" % data)], shared=ss, more='<calcPr fullCalcOnLoad="1"/>',
        extra=[("xl/drawings/drawing1.xml", H + '<xdr:wsDr xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing"><xdr:pic/><xdr:pic/><xdr:sp/></xdr:wsDr>'), ("xl/charts/chart1.xml", "<x/>"), ("xl/comments1.xml", H + "<comments %s><commentList><comment ref='A1'/></commentList></comments>" % S), ("xl/externalLinks/externalLink1.xml", "<x/>")])))
    save("shapes.xlsx", pack([(n, x.replace("</cellXfs>", '</cellXfs><dxfs><dxf><numFmt numFmtId="170" formatCode="&quot;never&quot;"/></dxf></dxfs>') if n == "xl/styles.xml" else x) for n, x in book([("S", "", "<sheetData>%s</sheetData>" % (
        row(1, c("A1", 1430, 17), c("B1", 123456789, 18), c("C1", 612345678, 19), c("D1", 5551234567, 20), c("E1", "1.5", 21), c("F1", 1234567, 22), c("G1", 1234567, 23), c("H1", 1234, 24)) +
        row(2, c("A2", 5, 17), c("B2", 7, 18), c("C2", 0, 17), c("D2", "14.5", 17), c("E2", -1430, 17), c("F2", 1234, 7))))])]))
    save("mac1904.xlsx", pack(book([("D", "", "<sheetData>%s</sheetData>" % row(1, c("A1", 0, 1), c("B1", "43904.25", 2), c("C1", 0, 14), c("D1", -5, 14), c("E1", 0, 15)))], wbpr='<workbookPr date1904="1"/>')))
    hid = "<cols><col min='2' max='2' hidden='1'/><col min='6' max='16384' width='0'/></cols><sheetData>" + row(1, c("A1", 1), c("B1", 2), c("C1", 3)) + row(2, c("A2", 4), a='hidden="1"') + row(3, c("A3", 5), a='hidden="1"') + row(4, a='hidden="1"') + row(5, c("A5", 6)) + "</sheetData>"
    one = lambda v: "<sheetData>%s</sheetData>" % row(1, c("A1", v))
    save("hidden.xlsx", pack(book([("Shown", "", hid), ("Lists", "hidden", one(777)), ("Deep", "veryHidden", one(888)), ("Empty", "", "<sheetData/>")])))
    big = "".join(row(i, *(c("%s%d" % (k, i), i * 7 % 1000 + j * 0.25) for j, k in enumerate("ABCDEFGHIJ"))) for i in range(1, 40001))
    save("big.xlsx", pack(book([("Big", "", "<sheetData>%s</sheetData>" % big), ("After", "", one(1))])))
    save("big.docx", pack(docx("".join(p("Paragraph %d about the garden and its soil, long enough to weigh something in the file." % i) for i in range(120000)))))
    # ---- hostile
    good = docx(p("hello"))
    save("bomb.docx", pack(docx("", raw=H + "<w:document %s><w:body>" % W + " " * (400 << 20))))
    save("bomb_total.docx", pack(docx(p("x"), [("word/styles.xml", H + "<w:styles %s>" % W + ("<!--%s-->" % ("ab" * 500 + "%d")) * 44000 % tuple(range(44000)) + "</w:styles>"), ("word/numbering.xml", H + "<w:numbering %s>" % W + ("<!--%s-->" % ("cd" * 500 + "%d")) * 44000 % tuple(range(44000)) + "</w:numbering>"),
        ("word/footnotes.xml", H + "<w:footnotes %s>" % W + ("<!--%s-->" % ("ef" * 500 + "%d")) * 44000 % tuple(range(44000)) + "</w:footnotes>")], BASE_R[:3])))
    ent = '<!DOCTYPE x [<!ENTITY a "ha"><!ENTITY b "&a;&a;&a;&a;"><!ENTITY s SYSTEM "http://127.0.0.1:9/leak">]>'
    doc = dict(good)["word/document.xml"]
    save("doctype.docx", pack(docx("", raw=doc.replace("<w:document", ent + "<w:document", 1).replace("hello", "&b;&s;"))))
    save("entity.docx", pack(docx("", raw=doc.replace("hello", "&b;"))))
    save("deep.docx", pack(docx("<w:sdt>" * 5000 + p("x") + "</w:sdt>" * 5000)))
    save("entries.docx", pack(good + [("x/%d" % i, b"") for i in range(10050)]))
    save("unclosed.docx", pack(docx("", raw=doc.replace("</w:body>", ""))))
    save("wrong_end.docx", pack(docx("", raw=doc.replace("</w:t>", "</w:x>"))))
    save("bad_utf8.docx", pack(docx("", raw=doc.encode().replace(b"hello", b"he\xff\xfelo"))))
    import warnings; warnings.simplefilter("ignore")
    save("twice.docx", pack(good + [("WORD/document.xml", doc.replace("hello", "other text"))]))
    ok = pack(good, zipfile.ZIP_STORED); i = ok.index(b"hello")
    save("crc.docx", ok[:i] + b"jello" + ok[i + 5:])
    ok = pack(good); save("cut.docx", ok[:len(ok) // 2])
    j = ok.index(b"word/document.xml", ok.index(b"PK\x03\x04", 10)); save("two_names.docx", ok[:j] + b"word/documenz.xml" + ok[j + 17:])
    k = ok.index(b"PK\x01\x02"); d = ok.index(b"word/document.xml", k) - 46
    sz = struct.unpack_from("<I", ok, d + 24)[0]; save("lies.docx", ok[:d + 24] + struct.pack("<I", sz - 1) + ok[d + 28:])
    save("zipcrypt.docx", b"".join([ok[:d + 8], struct.pack("<H", struct.unpack_from("<H", ok, d + 8)[0] | 1), ok[d + 10:]]))
    a = ok.index(b"PK\x01\x02"); first = struct.unpack_from("<I", ok, d + 42)[0]                  # two entries on one block
    e2 = ok.index(b"word/_rels/document.xml.rels", k) - 46; save("overlap.docx", ok[:e2 + 42] + struct.pack("<I", first) + ok[e2 + 46:])
    save("circle.xlsx", pack(book([("S", "", "<sheetData>%s</sheetData>" % row(1, c("A1", 99, t="s")))], shared=ss)))
    # ---- not readable, by what they are
    def ole(*names):
        ent = b""
        for n in ("Root Entry",) + names: b = n.encode("utf-16le"); ent += b.ljust(64, b"\0") + struct.pack("<HB", len(b) + 2, 5 if n == "Root Entry" else 2) + b"\0" * 61
        return b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\0" * 504 + b"\0" * 512 + ent.ljust(1024, b"\0")
    save("locked.docx", ole("EncryptionInfo", "EncryptedPackage")); save("old.doc", ole("1Table", "WordDocument")); save("old.xls", ole("Workbook")); save("mail.msg", ole("__properties_version1.0"))
    save("binary.xlsb", pack([("[Content_Types].xml", types(CT["xlsb"], "xl/workbook.bin"))])); save("slides.pptx", pack([("[Content_Types].xml", types(CT["pptx"], "ppt/presentation.xml"))]))
    long = '<package><metadata><dc:title>L&rsquo;&eacute;t&eacute;</dc:title></metadata><manifest><item id="a" href="c%200.xhtml"/><item id="b" href="../Text/./c1.xhtml#top"/><item id="c" href="gone.xhtml"/></manifest><spine><itemref idref="a"/><itemref idref="b"/><itemref idref="c"/><itemref idref="d"/></spine></package>'
    save("parts.epub", pack([("META-INF/container.xml", '<container><rootfiles><rootfile full-path="OEBPS/c.opf"/></rootfiles></container>'), ("OEBPS/c.opf", long),
        ("OEBPS/c 0.xhtml", "<p>&Agrave; No&euml;l, &ccedil;a va&nbsp;: &OElig;uvre &copy; 1900 &frac12; &yuml; &constructor; &#233;&#xE8;</p>"), ("Text/c1.xhtml", "<h1>Two</h1>")]))
    epub = lambda body: pack([("mimetype", "application/epub+zip"), ("META-INF/container.xml", '<container><rootfiles><rootfile full-path="b/c.opf"/></rootfiles></container>'),
        ("b/c.opf", '<package><dc:title>A small book</dc:title><manifest><item id="a" href="a.xhtml"/></manifest><spine><itemref idref="a"/></spine></package>'), ("b/a.xhtml", body)])
    save("small.epub", epub("<html><body><h1>One</h1><p>Caf\u00e9.</p></body></html>")); save("bomb.epub", epub("<p>" + " " * (300 << 20)))
    save("text.odt", pack([("mimetype", "application/vnd.oasis.opendocument.text")], 0)); save("novel.epub", pack([("mimetype", "application/epub+zip")], 0)); save("files.zip", pack([("inner.docx", ok), ("a.txt", "a")]))
    box = lambda b: struct.pack(">I", 24) + b"ftyp" + b + b"\0" * 12 + b"\1" * 40
    for n, b in {"photo.heic": box(b"heic"), "photo.jpg": box(b"mif1"), "p.avif": box(b"avif"), "film.mp4": box(b"isom"), "scan.tif": b"II*\0" + b"\1" * 60, "a.7z": b"7z\xbc\xaf\x27\x1c" + b"\1" * 60, "a.rar": b"Rar!\x1a\7\0" + b"\1" * 60, "a.gz": b"\x1f\x8b\x08\0" + b"\1" * 60,
                 "tool.exe": b"MZ\x90\0" + b"\0" * 60, "renamed.txt": b"MZ\x90\0" + b"\0" * 60, "lib.so": b"\x7fELF" + b"\1" * 60, "song.mp3": b"ID3\4\0" + b"\0" * 60, "s.wav": b"RIFF\x24\0\0\0WAVEfmt ", "u16.txt": "\ufeffbonjour".encode("utf-16le"), "u16b.csv": "a;b;c;d;e\n1;2;3;4;5\n".encode("utf-16le"),
                 "noise.dat": bytes((i * 7919 + i * i) % 256 for i in range(4096)), "paper.pdf": b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n", "memo.rtf": b"{\\rtf1\\ansi hello}", "fake.docx": b"just text", "pic.png": b"\x89PNG\r\n\x1a\n" + b"\0" * 40, "pic_as.txt": b"\xff\xd8\xff\xe0\0\x10JFIF",
                 "note.txt": "Bonjour, ceci est un texte. \u00e9\u00e8 \U0001F331\n".encode(), "latin1.txt": "d\u00e9j\u00e0 vu".encode("latin-1"), "page.xls": b"<html><table><tr><td>1</td></tr></table></html>", "empty.txt": b"", "new.docx": b"", "MZ.txt": b"MZ is a prefix used in this note", "pdf_notes.md": b"# Notes\nA PDF starts with %PDF-1.7.\n", "log.txt": b"\x1b[31mred\x1b[0m ok\n" * 20}.items(): save(n, b)
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    build()
    print(len(os.listdir(OUT)), "files in", OUT)
