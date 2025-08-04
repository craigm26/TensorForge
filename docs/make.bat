@REM Makefile for Sphinx documentation
@REM

@REM You can set these variables from the command line.
SET SPHINXOPTS=
SET SPHINXBUILD=sphinx-build
SET SOURCEDIR=.
SET BUILDDIR=_build

IF "%1" == "" goto help

IF "%1" == "help" (
	:help
	@echo.
	@echo Please use `make ^<target^>` where ^<target^> is one of
	@echo.
	@echo   html       to make standalone HTML files
	@echo   dirhtml    to make HTML files named index.html in directories
	@echo   singlehtml to make a single large HTML file
	@echo   pickle     to make pickle files
	@echo   json       to make JSON files
	@echo   htmlhelp   to make HTML files and a HTML help project
	@echo   qthelp     to make HTML files and a qthelp project
	@echo   applehelp  to make an Apple Help Book
	@echo   devhelp    to make HTML files and a Devhelp project
	@echo   epub       to make an epub
	@echo   latex      to make LaTeX files, you can set PAPER=a4 or PAPER=letter
	@echo   latexpdf   to make LaTeX files and run them through pdflatex
	@echo   latexpdfja to make LaTeX files and run them through platex/dvipdfmx
	@echo   text       to make text files
	@echo   man        to make manual pages
	@echo   texinfo    to make Texinfo files
	@echo   info       to make Texinfo files and run them through makeinfo
	@echo   gettext    to make PO message catalogs
	@echo   changes    to make an overview of all changed/added/deprecated items
	@echo   xml        to make Docutils-native XML files
	@echo   pseudoxml  to make pseudoxml-XML files for display purposes
	@echo   linkcheck  to check all external links for integrity
	@echo   doctest    to run all doctests embedded in the documentation (if enabled)
	@echo   coverage   to run coverage check of the documentation (if enabled)
	@echo   dummy      to check syntax errors of document sources
	@echo.
	goto end
)
IF "%1" == "clean" (
	for /d %%i in (%BUILDDIR%\*) do rmdir /s /q %%i
	del /q %BUILDDIR%\*
	goto end
)
IF "%1" == "html-fast" (
	%SPHINXBUILD% -M html %SOURCEDIR% %BUILDDIR% %SPHINXOPTS% -j auto
	goto end
)
IF "%1" == "serve" (
	cd %BUILDDIR%\html
	python -m http.server 8000
	goto end
)
IF "%1" == "dev-html" (
	%SPHINXBUILD% -M html %SOURCEDIR% %BUILDDIR% %SPHINXOPTS% -W --keep-going
	goto end
)
IF "%1" == "check" (
	%SPHINXBUILD% -M linkcheck %SOURCEDIR% %BUILDDIR% %SPHINXOPTS%
	goto end
)
IF "%1" == "spelling" (
	%SPHINXBUILD% -M spelling %SOURCEDIR% %BUILDDIR% %SPHINXOPTS%
	goto end
)

%SPHINXBUILD% -M %1 %SOURCEDIR% %BUILDDIR% %SPHINXOPTS%
goto end

:end 