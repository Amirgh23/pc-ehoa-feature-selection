$ErrorActionPreference = "Stop"

Push-Location paper
try {
    pdflatex --enable-installer --interaction=nonstopmode --halt-on-error main.tex
    bibtex main
    pdflatex --enable-installer --interaction=nonstopmode --halt-on-error main.tex
    pdflatex --enable-installer --interaction=nonstopmode --halt-on-error main.tex
    Copy-Item -LiteralPath "main.pdf" -Destination "pc_ehoa_paper.pdf" -Force
    Write-Host "Paper built: paper/pc_ehoa_paper.pdf"
}
finally {
    Pop-Location
}
