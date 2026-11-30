"""Interface texts in Portuguese (default) and English.

Use t("key", name=value) in the UI. Every key must exist in both languages
(tests/test_ui_logic.py checks that every t("…") used in the code is defined).
"""
from __future__ import annotations

LANGUAGES = {"pt": "Português (Brasil)", "en": "English"}

TEXTS: dict[str, dict[str, str]] = {
    # ── App shell ─────────────────────────────────────────────────────────
    "app.subtitle": {"pt": "Extração local de PDF para Markdown com modelo de linguagem visual",
                     "en": "Local PDF → Markdown extraction with a vision-language model"},
    "nav.process": {"pt": "① Processar", "en": "① Process"},
    "nav.review": {"pt": "② Revisar", "en": "② Review"},
    "nav.search": {"pt": "Buscar", "en": "Search"},
    "nav.history": {"pt": "Histórico", "en": "History"},
    "nav.settings": {"pt": "Configurações", "en": "Settings"},
    "nav.advanced": {"pt": "Avançado", "en": "Advanced"},
    "setup.needed": {"pt": "Configuração necessária neste computador (**{machine}**) — não encontrado: {items}. "
                           "Abra **Configurações → Caminhos neste computador** (Procurar… ou Detectar automaticamente).",
                     "en": "Setup needed on this computer (**{machine}**) — not found: {items}. "
                           "Open **Settings → Paths on this computer** (Browse… or Auto-detect)."},
    "setup.searching": {"pt": "Primeira execução em “{machine}”: procurando llama-server, o modelo e o Poppler…",
                        "en": "First run on “{machine}”: looking for llama-server, the model and Poppler…"},
    "setup.found_saved": {"pt": "Tudo encontrado neste computador e salvo.", "en": "Found everything on this computer and saved it."},
    "starting_server": {"pt": "Iniciando o llama-server (carregar o modelo pode levar um minuto)…",
                        "en": "Starting llama-server (loading the model can take a minute)…"},
    "path.server_path": {"pt": "llama-server", "en": "llama-server"},
    "path.model_path": {"pt": "modelo (.gguf)", "en": "model (.gguf)"},
    "path.mmproj_path": {"pt": "projetor mmproj (.gguf)", "en": "mmproj projector (.gguf)"},
    "path.poppler_default_path": {"pt": "Poppler (pdftoppm)", "en": "Poppler (pdftoppm)"},
    "path.data_dir": {"pt": "pasta de dados", "en": "data folder"},

    # ── Sidebar ───────────────────────────────────────────────────────────
    "sb.status.online": {"pt": "Pronto", "en": "Ready"},
    "sb.status.loading": {"pt": "Carregando modelo…", "en": "Loading model…"},
    "sb.status.offline": {"pt": "Desligado", "en": "Off"},
    "sb.status.online_help": {"pt": "O modelo está carregado e pronto para processar.",
                              "en": "The model is loaded and ready to process."},
    "sb.status.loading_help": {"pt": "O servidor está carregando o modelo na memória.",
                               "en": "The server is loading the model into memory."},
    "sb.status.offline_help": {"pt": "Ligue o servidor para processar documentos.",
                               "en": "Turn the server on to process documents."},
    "sb.status.conflict": {"pt": "Porta ocupada", "en": "Port in use"},
    "sb.status.conflict_help": {"pt": "A porta {port} está sendo usada por {owner}, que não é o llama-server. "
                                      "O LIDOC precisa de uma porta só para ele.",
                                "en": "Port {port} is used by {owner}, which is not llama-server. "
                                      "LIDOC needs a port of its own."},
    "sb.use_free_port": {"pt": "Usar outra porta livre", "en": "Use another free port"},
    "sb.port_changed": {"pt": "O LIDOC agora usa a porta {port} (salvo para este computador).",
                        "en": "LIDOC now uses port {port} (saved for this computer)."},
    "sb.started_elsewhere": {"pt": "Este llama-server foi iniciado fora do aplicativo — desligue-o onde ele foi "
                                   "iniciado.",
                             "en": "This llama-server was started outside the app — stop it where it was started."},
    "sb.need_setup": {"pt": "Configure primeiro os caminhos do modelo em Configurações.",
                      "en": "Set the model paths in Settings first."},
    "sb.turn_on": {"pt": "Ligar servidor", "en": "Turn server on"},
    "sb.turn_off": {"pt": "Desligar servidor", "en": "Turn server off"},
    "sb.busy": {"pt": "Indisponível durante um processamento.", "en": "Unavailable while processing."},
    "sb.external": {"pt": "O servidor é gerenciado fora deste aplicativo. Inicie o llama-server no computador hospedeiro.",
                    "en": "The server is managed outside this app. Start llama-server on the host."},
    "sb.model": {"pt": "Modelo", "en": "Model"},
    "sb.language": {"pt": "Idioma", "en": "Language"},
    "sb.tech": {"pt": "Detalhes técnicos", "en": "Technical details"},
    "sb.machine": {"pt": "Computador", "en": "Computer"},
    "priv.ok": {"pt": "100% local", "en": "100% local"},
    "priv.warn": {"pt": "Privacidade: verificar", "en": "Privacy: check"},
    "priv.intro": {"pt": "Verificações feitas agora por este aplicativo:", "en": "Checks made by this app right now:"},
    "priv.llama_local": {"pt": "Servidor do modelo aceita conexões só deste computador ({host})",
                         "en": "Model server only accepts connections from this computer ({host})"},
    "priv.llama_open": {"pt": "Servidor do modelo aberto na rede ({host}) — defina uma chave de API",
                        "en": "Model server open to the network ({host}) — set an API key"},
    "priv.llama_open_key": {"pt": "Servidor do modelo aberto na rede ({host}), protegido por chave de API",
                            "en": "Model server open to the network ({host}), protected by an API key"},
    "priv.api_local": {"pt": "Inferência enviada para um endereço local ({url})",
                       "en": "Inference sent to a local address ({url})"},
    "priv.api_remote": {"pt": "Inferência enviada para um endereço externo ({url})",
                        "en": "Inference sent to an external address ({url})"},
    "priv.ui_local": {"pt": "Esta interface só é acessível deste computador",
                      "en": "This interface is only reachable from this computer"},
    "priv.ui_open": {"pt": "Esta interface está acessível na rede — inicie pelo LIDOC.exe ou launcher.py",
                     "en": "This interface is reachable from the network — start it with LIDOC.exe or launcher.py"},
    "priv.ui_docker": {"pt": "Interface em contêiner, publicada só em 127.0.0.1 pelo docker-compose",
                       "en": "Interface in a container, published only on 127.0.0.1 by docker-compose"},
    "priv.telemetry": {"pt": "Estatísticas de uso do Streamlit desativadas", "en": "Streamlit usage statistics disabled"},
    "priv.telemetry_on": {"pt": "Estatísticas de uso do Streamlit ATIVADAS", "en": "Streamlit usage statistics ENABLED"},
    "priv.fonts": {"pt": "Nenhuma fonte ou script externo é carregado", "en": "No external fonts or scripts are loaded"},

    # ── ① Process ─────────────────────────────────────────────────────────
    "p.step1": {"pt": "Escolher documentos", "en": "Choose documents"},
    "p.step2": {"pt": "Processar", "en": "Process"},
    "p.folder": {"pt": "Pasta", "en": "Folder"},
    "p.folder_root": {"pt": "{name} (pasta de dados)", "en": "{name} (data folder)"},
    "p.other_folder": {"pt": "…ou outra pasta", "en": "…or another folder"},
    "p.other_folder_ph": {"pt": r"ex.: D:\Documentos\Lote1", "en": r"e.g. D:\Documents\Batch1"},
    "p.other_folder_help": {"pt": "Caminho completo, ~/…, %USERPROFILE%\\… ou relativo à pasta do programa.",
                            "en": "Full path, ~/…, %USERPROFILE%\\… or relative to the program folder."},
    "browse": {"pt": "Procurar…", "en": "Browse…"},
    "p.folder_missing": {"pt": "Pasta não encontrada: {path}", "en": "Folder not found: {path}"},
    "p.no_pdfs": {"pt": "Nenhum PDF nesta pasta.", "en": "No PDF in this folder."},
    "p.looking_in": {"pt": "Procurando PDFs em:", "en": "Looking for PDFs in:"},
    "p.no_pdfs_help": {"pt": "Não há nenhum PDF em {path}. Coloque os arquivos nessa pasta (botão Abrir pasta), "
                             "escolha outra pasta com Procurar…, ou arraste os PDFs aqui embaixo.",
                       "en": "There is no PDF in {path}. Put the files in that folder (Open folder button), "
                             "choose another folder with Browse…, or drag the PDFs below."},
    "p.pdfs_in_sub": {"pt": "Esta pasta não tem PDFs diretamente, mas as subpastas abaixo têm {n} no total. "
                            "Escolha uma:",
                      "en": "This folder has no PDFs itself, but the subfolders below have {n} in total. "
                            "Pick one:"},
    "p.use_sub": {"pt": "📁 {name} — {n} PDF(s)", "en": "📁 {name} — {n} PDF(s)"},
    "p.use_recent": {"pt": "🕘 Usar a pasta recente “{name}” — {n} PDF(s)", "en": "🕘 Use recent folder “{name}” — {n} PDF(s)"},
    "p.upload": {"pt": "Adicionar PDFs (arrastar e soltar)", "en": "Add PDFs (drag and drop)"},
    "p.upload_help": {"pt": "Os arquivos são copiados para {folder}. A cópia é feita dentro deste computador — "
                            "nada vai para a internet.",
                      "en": "Files are copied to {folder}. The copy happens on this computer — nothing goes "
                            "to the internet."},
    "p.uploaded": {"pt": "{n} PDF(s) adicionado(s) à pasta.", "en": "{n} PDF(s) added to the folder."},
    "p.upload_not_pdf": {"pt": "Ignorados (não são PDFs válidos): {names}", "en": "Skipped (not valid PDFs): {names}"},
    "p.col.use": {"pt": "Processar", "en": "Process"},
    "p.col.file": {"pt": "Arquivo", "en": "File"},
    "p.col.pages": {"pt": "Páginas", "en": "Pages"},
    "p.col.size": {"pt": "Tamanho (MB)", "en": "Size (MB)"},
    "p.col.kind": {"pt": "Tipo", "en": "Type"},
    "kind.digital": {"pt": "Digital (tem texto)", "en": "Digital (has text)"},
    "kind.scanned": {"pt": "Digitalizado (imagem)", "en": "Scanned (image)"},
    "kind.mixed": {"pt": "Misto", "en": "Mixed"},
    "kind.?": {"pt": "Não foi possível ler", "en": "Could not read"},
    "p.selection": {"pt": "**{n}** de {total} arquivo(s) selecionado(s) · **{pages}** páginas",
                    "en": "**{n}** of {total} file(s) selected · **{pages}** pages"},
    "p.estimate": {"pt": " · ≈ {time} (pela média da execução anterior)", "en": " · ≈ {time} (based on the previous run)"},
    "p.options": {"pt": "Opções de extração", "en": "Extraction options"},
    "p.profile": {"pt": "Perfil: **{name}** — altere em Configurações.", "en": "Profile: **{name}** — change it in Settings."},
    "p.anchoring": {"pt": "Usar ancoragem de texto", "en": "Use text anchoring"},
    "p.anchoring_help": {"pt": "Acrescenta ao prompt o texto embutido no PDF (pypdf, com coordenadas aproximadas). "
                               "Desligado por padrão: o pipeline oficial do olmOCR 2 não usa ancoragem e o modelo "
                               "foi treinado sem ela. Não tem efeito em páginas digitalizadas.",
                         "en": "Appends the PDF's embedded text (pypdf, approximate coordinates) to the prompt. "
                               "Off by default: the official olmOCR 2 pipeline does not use anchoring and the model "
                               "was trained without it. No effect on scanned pages."},
    "p.anchoring_scanned": {"pt": "Os arquivos selecionados são digitalizados: a ancoragem não terá efeito.",
                            "en": "The selected files are scanned: anchoring will have no effect."},
    "p.prompt": {"pt": "Prompt (padrão = prompt oficial do olmOCR 2)", "en": "Prompt (default = official olmOCR 2 prompt)"},
    "p.reset_prompt": {"pt": "Restaurar prompt padrão", "en": "Reset prompt to default"},
    "p.dpi": {"pt": "DPI mínimo de renderização", "en": "Minimum render DPI"},
    "p.dpi_help": {"pt": "As páginas são renderizadas em max(este valor, o DPI que dá 1288 px) e redimensionadas para "
                         "1288 px no lado maior — a resolução de treinamento do olmOCR 2.",
                   "en": "Pages are rendered at max(this, the DPI giving 1288 px) and resized to 1288 px on the longest "
                         "side — the resolution olmOCR 2 was trained with."},
    "p.start": {"pt": "Iniciar", "en": "Start"},
    "p.stop": {"pt": "Parar", "en": "Stop"},
    "p.why.server": {"pt": "Ligue o servidor (barra lateral) para iniciar.", "en": "Turn the server on (sidebar) to start."},
    "p.why.loading": {"pt": "Aguarde: o modelo ainda está carregando.", "en": "Wait: the model is still loading."},
    "p.why.conflict": {"pt": "A porta do servidor está ocupada por outro programa — veja a barra lateral.",
                       "en": "The server port is taken by another program — see the sidebar."},
    "p.why.nofiles": {"pt": "Selecione ao menos um PDF.", "en": "Select at least one PDF."},
    "p.progress": {"pt": "{done}/{total} páginas", "en": "{done}/{total} pages"},
    "p.remaining": {"pt": " · ≈ {time} restantes", "en": " · ≈ {time} left"},
    "p.preparing": {"pt": "Preparando…", "en": "Preparing…"},
    "p.col.doc": {"pt": "Documento", "en": "Document"},
    "p.col.done": {"pt": "Páginas", "en": "Pages"},
    "p.col.ok": {"pt": "OK", "en": "OK"},
    "p.col.partial": {"pt": "Parciais", "en": "Partial"},
    "p.col.failed": {"pt": "Falhas", "en": "Failed"},
    "p.col.spp": {"pt": "s/página", "en": "s/page"},
    "p.col.state": {"pt": "Situação", "en": "Status"},
    "state.waiting": {"pt": "Aguardando", "en": "Waiting"},
    "state.running": {"pt": "Processando", "en": "Processing"},
    "state.done": {"pt": "Concluído", "en": "Done"},
    "state.stopped": {"pt": "Interrompido", "en": "Stopped"},
    "p.finished": {"pt": "Concluído: {pages} páginas de {files} arquivo(s) em {time}",
                   "en": "Finished: {pages} pages from {files} file(s) in {time}"},
    "p.finished_issues": {"pt": " — {failed} falha(s), {partial} parcial(is)", "en": " — {failed} failed, {partial} partial"},
    "p.stopped": {"pt": "Interrompido pelo usuário após {pages} páginas.", "en": "Stopped by the user after {pages} pages."},
    "p.output": {"pt": "Resultados em", "en": "Results in"},
    "p.go_review": {"pt": "Revisar resultados", "en": "Review results"},
    "open_folder": {"pt": "Abrir pasta", "en": "Open folder"},
    "zip.prepare": {"pt": "Preparar .zip", "en": "Prepare .zip"},
    "zip.download": {"pt": "Baixar .zip", "en": "Download .zip"},
    "p.worker_error": {"pt": "Erro no processamento: {error}", "en": "Processing error: {error}"},

    # ── ② Review ──────────────────────────────────────────────────────────
    "r.none": {"pt": "Ainda não há resultados. Processe documentos em **① Processar**.",
               "en": "No results yet. Process documents in **① Process**."},
    "r.run": {"pt": "Execução", "en": "Run"},
    "r.running": {"pt": "Esta execução ainda está em andamento — as páginas aparecem à medida que terminam.",
                  "en": "This run is still in progress — pages appear as they finish."},
    "r.refresh": {"pt": "Atualizar", "en": "Refresh"},
    "r.metrics": {"pt": "{pages} páginas · {failed} falhas · {partial} parciais · {corrected} corrigidas",
                  "en": "{pages} pages · {failed} failed · {partial} partial · {corrected} corrected"},
    "r.doc": {"pt": "Documento", "en": "Document"},
    "r.filter": {"pt": "Mostrar", "en": "Show"},
    "r.filter.all": {"pt": "Todas", "en": "All"},
    "r.filter.problems": {"pt": "Só problemas", "en": "Problems only"},
    "r.filter.corrected": {"pt": "Corrigidas", "en": "Corrected"},
    "r.filter_empty": {"pt": "Nenhuma página desta execução corresponde a este filtro.",
                       "en": "No page in this run matches this filter."},
    "r.page": {"pt": "Página", "en": "Page"},
    "r.prev": {"pt": "Anterior", "en": "Previous"},
    "r.next": {"pt": "Próxima", "en": "Next"},
    "r.zoom": {"pt": "Zoom", "en": "Zoom"},
    "r.pdf_missing": {"pt": "PDF original não encontrado em {path} (foi movido?).",
                      "en": "Original PDF not found at {path} (was it moved?)."},
    "r.tab.text": {"pt": "Texto", "en": "Text"},
    "r.tab.markdown": {"pt": "Markdown", "en": "Markdown"},
    "r.tab.correct": {"pt": "Corrigir", "en": "Correct"},
    "r.correct_help": {"pt": "Edite o texto e salve. A correção fica em corrections/ dentro da pasta da execução e "
                             "pode servir de texto de referência para medir a fidelidade do OCR.",
                       "en": "Edit the text and save. The correction is stored in corrections/ inside the run folder "
                             "and can serve as reference text to measure OCR accuracy."},
    "r.save": {"pt": "Salvar correção", "en": "Save correction"},
    "r.revert": {"pt": "Voltar ao texto do modelo", "en": "Revert to model output"},
    "r.saved": {"pt": "Correção salva.", "en": "Correction saved."},
    "r.reverted": {"pt": "Correção removida.", "en": "Correction removed."},
    "r.empty_page": {"pt": "*(página vazia)*", "en": "*(empty page)*"},
    "r.failed": {"pt": "Esta página não pôde ser processada: {error}", "en": "This page could not be processed: {error}"},
    "r.download_md": {"pt": "Baixar {name}.md", "en": "Download {name}.md"},
    "r.details": {"pt": "Detalhes técnicos da página", "en": "Page technical details"},
    "r.leg.label": {"pt": "Legibilidade (pela imagem)", "en": "Legibility (from the image)"},
    "r.leg.help": {"pt": "Classifique olhando só a imagem, antes de ler o texto do modelo. Ilegível = mais da metade "
                         "do texto não pode ser lida; essas páginas ficam fora do CER/WER. Clique de novo para limpar.",
                   "en": "Classify from the image only, before reading the model output. Illegible = more than half "
                         "of the text cannot be read; such pages are left out of CER/WER. Click again to clear."},
    "r.leg.legible": {"pt": "Legível", "en": "Legible"},
    "r.leg.partial": {"pt": "Parcialmente legível", "en": "Partly legible"},
    "r.leg.illegible": {"pt": "Ilegível", "en": "Illegible"},
    "r.blind": {"pt": "Classificar antes", "en": "Classify first"},
    "r.blind_help": {"pt": "Esconde o texto do modelo até a legibilidade da página ser classificada, para que a "
                           "qualidade da extração não influencie a classificação.",
                     "en": "Hides the model output until the page legibility is classified, so the extraction "
                           "quality cannot influence the decision."},
    "r.blind_wait": {"pt": "Classifique a legibilidade da página (à esquerda) para ver o texto do modelo.",
                     "en": "Classify the page legibility (on the left) to see the model output."},
    "r.badge.ok": {"pt": "OK", "en": "OK"},
    "r.badge.partial": {"pt": "Parcial", "en": "Partial"},
    "r.badge.failed": {"pt": "Falhou", "en": "Failed"},
    "r.badge.corrected": {"pt": "Corrigida", "en": "Corrected"},
    "r.badge.rotated": {"pt": "Girada {deg}°", "en": "Rotated {deg}°"},
    "r.badge.attempts": {"pt": "{n} tentativas", "en": "{n} attempts"},
    "r.stats": {"pt": "{sec} s · {tokens} tokens · {dpi} DPI · {lang}", "en": "{sec} s · {tokens} tokens · {dpi} DPI · {lang}"},

    # ── Search ────────────────────────────────────────────────────────────
    "s.title": {"pt": "Buscar no texto extraído", "en": "Search the extracted text"},
    "s.query": {"pt": "Palavras ou \"frase exata\"", "en": "Words or \"exact phrase\""},
    "s.help": {"pt": "Ignora maiúsculas e acentos (\"acao\" encontra \"Ação\"). Todas as palavras precisam estar na página.",
               "en": "Ignores case and accents (\"acao\" finds \"Ação\"). All words must be on the page."},
    "s.scope": {"pt": "Onde", "en": "Where"},
    "s.scope.current": {"pt": "Execução selecionada", "en": "Selected run"},
    "s.scope.all": {"pt": "Todas as execuções", "en": "All runs"},
    "s.count": {"pt": "{n} página(s) encontrada(s)", "en": "{n} page(s) found"},
    "s.none": {"pt": "Nada encontrado.", "en": "Nothing found."},
    "s.open": {"pt": "Abrir", "en": "Open"},
    "s.more": {"pt": "Mostrando {shown} de {n}.", "en": "Showing {shown} of {n}."},

    # ── History ───────────────────────────────────────────────────────────
    "h.title": {"pt": "Execuções anteriores", "en": "Previous runs"},
    "h.none": {"pt": "Nenhuma execução encontrada em {path}.", "en": "No runs found in {path}."},
    "h.col.date": {"pt": "Data", "en": "Date"},
    "h.col.folder": {"pt": "Pasta", "en": "Folder"},
    "h.col.files": {"pt": "Arquivos", "en": "Files"},
    "h.col.pages": {"pt": "Páginas", "en": "Pages"},
    "h.col.failed": {"pt": "Falhas", "en": "Failed"},
    "h.col.partial": {"pt": "Parciais", "en": "Partial"},
    "h.col.corrected": {"pt": "Corrigidas", "en": "Corrected"},
    "h.col.spp": {"pt": "s/página", "en": "s/page"},
    "h.col.model": {"pt": "Modelo", "en": "Model"},
    "h.col.anchor": {"pt": "Ancoragem", "en": "Anchoring"},
    "h.col.format": {"pt": "Imagem", "en": "Image"},
    "h.select_hint": {"pt": "Selecione uma linha para abrir, baixar ou comparar.", "en": "Select a row to open, download or compare."},
    "h.open": {"pt": "Abrir para revisão", "en": "Open for review"},
    "h.acc.title": {"pt": "Acurácia do OCR (CER / WER)", "en": "OCR accuracy (CER / WER)"},
    "h.acc.help": {"pt": "Compara o texto original do modelo com o texto que você corrigiu em ② Revisar (a referência). "
                         "Só páginas corrigidas entram. CER = erros de caractere, WER = erros de palavra; formatação "
                         "Markdown/HTML e figuras são ignoradas; maiúsculas e acentos contam.",
                   "en": "Compares the model's original text with the text you corrected in ② Review (the reference). "
                         "Only corrected pages count. CER = character errors, WER = word errors; Markdown/HTML "
                         "formatting and figures are ignored; case and accents count."},
    "h.acc.run": {"pt": "Execução", "en": "Run"},
    "h.acc.none": {"pt": "Esta execução não tem páginas corrigidas. Corrija páginas em ② Revisar para usá-las como referência.",
                   "en": "This run has no corrected pages. Correct pages in ② Review to use them as the reference."},
    "h.acc.pages": {"pt": "Páginas de referência", "en": "Reference pages"},
    "h.acc.chars": {"pt": "Caracteres de referência", "en": "Reference characters"},
    "h.acc.detail": {"pt": "Média por página — CER {cm} % (mediana {cmed} %), WER {wm} % (mediana {wmed} %). "
                           "CER e WER acima são a razão entre o total de erros e o total de referência.",
                     "en": "Per-page mean — CER {cm} % (median {cmed} %), WER {wm} % (median {wmed} %). "
                           "CER and WER above are total errors divided by total reference length."},
    "h.acc.csv": {"pt": "Baixar CSV por página", "en": "Download per-page CSV"},
    "h.acc.by_leg": {"pt": "Por legibilidade", "en": "By legibility"},
    "h.acc.leg": {"pt": "Legibilidade", "en": "Legibility"},
    "h.acc.unclassified": {"pt": "Não classificada", "en": "Not classified"},
    "h.acc.shares": {"pt": "Páginas classificadas —", "en": "Classified pages —"},
    "h.acc.illegible": {"pt": "{n} página(s) ilegível(is) fora do CER/WER; o modelo produziu nelas, em média, {chars} "
                              "caracteres (texto possivelmente inventado).",
                        "en": "{n} illegible page(s) left out of CER/WER; on them the model produced {chars} "
                              "characters on average (possibly invented text)."},
    "h.compare": {"pt": "Comparar duas execuções", "en": "Compare two runs"},
    "h.compare_help": {"pt": "Ex.: com e sem ancoragem, ou Q4_K_M × Q8_0. Só as páginas presentes nas duas são comparadas.",
                       "en": "E.g. with and without anchoring, or Q4_K_M vs Q8_0. Only pages present in both are compared."},
    "h.run_a": {"pt": "Execução A", "en": "Run A"},
    "h.run_b": {"pt": "Execução B", "en": "Run B"},
    "h.need_two": {"pt": "São necessárias ao menos duas execuções.", "en": "At least two runs are needed."},
    "h.same": {"pt": "Escolha duas execuções diferentes.", "en": "Choose two different runs."},
    "h.no_common": {"pt": "As execuções não têm páginas em comum.", "en": "The runs have no pages in common."},
    "h.metric": {"pt": "Métrica", "en": "Metric"},
    "h.m.pages": {"pt": "Páginas", "en": "Pages"},
    "h.m.failed": {"pt": "Falhas", "en": "Failed"},
    "h.m.partial": {"pt": "Parciais", "en": "Partial"},
    "h.m.spp": {"pt": "Inferência média (s/página)", "en": "Mean inference (s/page)"},
    "h.m.tokens": {"pt": "Tokens", "en": "Tokens"},
    "h.m.sim": {"pt": "Similaridade média do texto", "en": "Mean text similarity"},
    "h.col.sim": {"pt": "Similaridade (%)", "en": "Similarity (%)"},
    "h.col.page": {"pt": "Página", "en": "Page"},
    "h.diff_hint": {"pt": "Selecione uma página para ver as diferenças (vermelho = só em A, verde = só em B).",
                    "en": "Select a page to see the differences (red = only in A, green = only in B)."},

    # ── Settings ──────────────────────────────────────────────────────────
    "st.basic": {"pt": "Básico", "en": "Basic"},
    "st.profile": {"pt": "Perfil de processamento", "en": "Processing profile"},
    "preset.quality": {"pt": "Qualidade", "en": "Quality"},
    "preset.fast": {"pt": "Rápido", "en": "Fast"},
    "preset.reproducible": {"pt": "Reprodutível", "en": "Reproducible"},
    "preset.custom": {"pt": "Personalizado", "en": "Custom"},
    "preset.quality_help": {"pt": "Comportamento oficial do olmOCR: imagem PNG sem perdas, até 8 tentativas com temperatura crescente.",
                            "en": "Official olmOCR behaviour: lossless PNG, up to 8 attempts with rising temperature."},
    "preset.fast_help": {"pt": "Imagem JPEG menor, no máximo 2 tentativas, saídas mais curtas. Bom para testes rápidos.",
                         "en": "Smaller JPEG image, at most 2 attempts, shorter outputs. Good for quick tests."},
    "preset.reproducible_help": {"pt": "Temperatura 0 e semente fixa: reprocessar dá exatamente o mesmo texto. Ideal para experimentos.",
                                 "en": "Temperature 0 and fixed seed: re-runs give exactly the same text. Best for experiments."},
    "preset.custom_help": {"pt": "Valores ajustados manualmente em Avançado.", "en": "Values set manually in Advanced."},
    "st.paths": {"pt": "Caminhos neste computador", "en": "Paths on this computer"},
    "st.paths_help": {"pt": "Salvos só para **{machine}** — outros computadores mantêm os seus no mesmo arquivo. "
                            "Variáveis de ambiente têm prioridade. Caminhos relativos partem da pasta do programa; "
                            "`~` e `%USERPROFILE%` são expandidos.",
                      "en": "Saved only for **{machine}** — other computers keep their own in the same file. "
                            "Environment variables take priority. Relative paths start at the program folder; "
                            "`~` and `%USERPROFILE%` are expanded."},
    "st.p.server_path": {"pt": "Executável do llama-server", "en": "llama-server executable"},
    "st.p.model_path": {"pt": "Modelo (.gguf)", "en": "Model (.gguf)"},
    "st.p.mmproj_path": {"pt": "Projetor multimodal (mmproj .gguf)", "en": "Multimodal projector (mmproj .gguf)"},
    "st.p.poppler_default_path": {"pt": "Pasta bin do Poppler (vazio = no PATH)", "en": "Poppler bin folder (empty = on PATH)"},
    "st.p.data_dir": {"pt": "Pasta de dados (listada em ① Processar)", "en": "Data folder (listed in ① Process)"},
    "st.p.mmproj_help": {"pt": "Obrigatório: sem ele o llama-server não lê imagens.", "en": "Required: without it llama-server cannot read images."},
    "st.found": {"pt": "encontrado", "en": "found"},
    "st.not_found": {"pt": "não encontrado neste computador", "en": "not found on this computer"},
    "st.src.env": {"pt": "variável de ambiente", "en": "environment variable"},
    "st.src.profile": {"pt": "salvo para este computador", "en": "saved for this computer"},
    "st.src.auto-detected": {"pt": "detectado automaticamente (ainda não salvo)", "en": "auto-detected (not saved yet)"},
    "st.src.default": {"pt": "padrão", "en": "default"},
    "st.src.missing": {"pt": "não definido", "en": "not set"},
    "st.src.edited": {"pt": "editado (ainda não salvo)", "en": "edited (not saved yet)"},
    "st.detect": {"pt": "Detectar automaticamente", "en": "Auto-detect"},
    "st.detect_help": {"pt": "Procura no PATH, na pasta do programa, nos modelos do LM Studio / Hugging Face / llama.cpp "
                             "e em pastas llama*/poppler*/models no topo de cada unidade.",
                       "en": "Searches PATH, the program folder, LM Studio / Hugging Face / llama.cpp model caches and "
                             "llama*/poppler*/models folders near the top of every drive."},
    "st.detecting": {"pt": "Procurando (alguns segundos)…", "en": "Searching (a few seconds)…"},
    "st.hint": {"pt": "Nome do modelo contém", "en": "Model name contains"},
    "st.hint_ph": {"pt": "vazio = qualquer modelo suportado", "en": "empty = any supported model"},
    "st.engine": {"pt": "Modelo de OCR", "en": "OCR model"},
    "st.engine_auto": {"pt": "Automático (pelo nome do arquivo: {name})", "en": "Automatic (from the file name: {name})"},
    "st.engine_unknown": {"pt": "não reconhecido → olmOCR 2", "en": "not recognised → olmOCR 2"},
    "st.engine_mismatch": {"pt": "O arquivo do modelo parece ser {file}, mas o modo escolhido é {chosen}. "
                                 "Prompts e formato de saída não vão corresponder.",
                           "en": "The model file looks like {file}, but the chosen mode is {chosen}. "
                                 "Prompts and output format will not match."},
    "p.engine": {"pt": "Modelo de OCR: **{name}**", "en": "OCR model: **{name}**"},
    "p.prompt_fixed": {"pt": "O MinerU usa prompts fixos do seu protocolo (detecção de layout, depois um prompt por "
                             "tipo de bloco). Não há prompt editável.",
                       "en": "MinerU uses the fixed prompts of its protocol (layout detection, then one prompt per "
                             "block type). There is no editable prompt."},
    "h.col.engine": {"pt": "Motor", "en": "Engine"},
    "dl.title": {"pt": "Baixar modelos", "en": "Download models"},
    "dl.note": {"pt": "Verificar e baixar acessa huggingface.co — nenhum documento é enviado. Os arquivos vão para "
                      "a pasta {folder} do programa (o download continua de onde parou se for interrompido).",
                "en": "Checking and downloading contacts huggingface.co — no document is sent. Files go to the "
                      "program's {folder} folder (an interrupted download resumes where it stopped)."},
    "dl.check_all": {"pt": "Verificar versões mais recentes de todos", "en": "Check latest versions of all"},
    "dl.check": {"pt": "Verificar versão mais recente", "en": "Check latest version"},
    "dl.checking": {"pt": "Consultando o Hugging Face…", "en": "Asking Hugging Face…"},
    "dl.none": {"pt": "Nenhum GGUF com modelo + mmproj encontrado ({error}).",
                "en": "No GGUF with model + mmproj found ({error})."},
    "dl.offline": {"pt": "Não foi possível listar as versões ({error}); mostrando a versão conhecida.",
                   "en": "Could not list versions ({error}); showing the known version."},
    "dl.version": {"pt": "Versão", "en": "Version"},
    "dl.latest": {"pt": "mais recente", "en": "latest"},
    "dl.model_file": {"pt": "Arquivo do modelo (quantização)", "en": "Model file (quantization)"},
    "dl.mmproj_file": {"pt": "Projetor (mmproj)", "en": "Projector (mmproj)"},
    "dl.total": {"pt": "total {size}", "en": "total {size}"},
    "dl.download": {"pt": "Baixar ({size})", "en": "Download ({size})"},
    "dl.progress": {"pt": "{pct}% · {done} de {total} · {speed} MB/s · ≈ {left} restantes",
                    "en": "{pct}% · {done} of {total} · {speed} MB/s · ≈ {left} left"},
    "dl.cancel": {"pt": "Cancelar download", "en": "Cancel download"},
    "dl.cancelled": {"pt": "Download cancelado — clicar em Baixar continua de onde parou.",
                     "en": "Download cancelled — clicking Download resumes where it stopped."},
    "dl.error": {"pt": "Erro no download: {error}", "en": "Download error: {error}"},
    "dl.downloaded": {"pt": "Baixado neste computador", "en": "Downloaded on this computer"},
    "dl.use": {"pt": "Usar este modelo", "en": "Use this model"},
    "dl.in_use": {"pt": "em uso", "en": "in use"},
    "dl.used": {"pt": "Modelo configurado — ligue o servidor na barra lateral.",
                "en": "Model configured — turn the server on in the sidebar."},
    "dl.used_restarted": {"pt": "Modelo configurado e servidor reiniciado.", "en": "Model configured and server restarted."},
    "tl.title": {"pt": "Baixar programas necessários", "en": "Download required programs"},
    "tl.note": {"pt": "Verificar e baixar acessa github.com, direto das páginas oficiais de cada projeto — nenhum "
                      "documento é enviado. Os arquivos vão para as pastas {bin} (llama-server) e {poppler} (Poppler) "
                      "do programa; o LIDOC não distribui esses programas.",
                "en": "Checking and downloading contacts github.com, straight from each project's official page — no "
                      "document is sent. Files go to the program's {bin} (llama-server) and {poppler} (Poppler) "
                      "folders; LIDOC does not redistribute these programs."},
    "tl.llama": {"pt": "llama-server (llama.cpp) — roda o modelo na sua placa de vídeo",
                 "en": "llama-server (llama.cpp) — runs the model on your graphics card"},
    "tl.llama_help": {"pt": "Placa detectada: {gpu}. CUDA é para NVIDIA; Vulkan funciona em AMD, Intel e também em "
                            "NVIDIA. CPU só se não houver placa compatível (bem mais lento).",
                      "en": "Detected GPU: {gpu}. CUDA is for NVIDIA; Vulkan works on AMD, Intel and NVIDIA too. "
                            "CPU only if there is no compatible GPU (much slower)."},
    "tl.poppler": {"pt": "Poppler — converte as páginas do PDF em imagens",
                   "en": "Poppler — turns PDF pages into images"},
    "tl.poppler_help": {"pt": "Versão para Windows mantida pela comunidade (licença GPL).",
                        "en": "Windows build maintained by the community (GPL license)."},
    "tl.backend": {"pt": "Versão para a sua placa", "en": "Build for your hardware"},
    "tl.rec": {"pt": "recomendado", "en": "recommended"},
    "tl.check": {"pt": "Verificar versão mais recente", "en": "Check latest version"},
    "tl.checking": {"pt": "Consultando o GitHub…", "en": "Asking GitHub…"},
    "tl.check_failed": {"pt": "Não foi possível consultar o GitHub ({error}).",
                        "en": "Could not reach GitHub ({error})."},
    "tl.install": {"pt": "Baixar e instalar ({size})", "en": "Download and install ({size})"},
    "tl.extracting": {"pt": "Verificando e extraindo os arquivos…", "en": "Verifying and extracting the files…"},
    "tl.installed": {"pt": "Instalado neste computador", "en": "Installed on this computer"},
    "tl.use": {"pt": "Usar este", "en": "Use this one"},
    "tl.used": {"pt": "Caminho configurado e salvo.", "en": "Path configured and saved."},
    "r.badge.blocks": {"pt": "{n} blocos", "en": "{n} blocks"},
    "st.det_time": {"pt": "Busca concluída em {sec} s.", "en": "Search finished in {sec} s."},
    "st.det_server": {"pt": "llama-server encontrados (melhor primeiro para esta GPU {gpu})",
                      "en": "llama-server found (best first for this {gpu} GPU)"},
    "st.det_model": {"pt": "Modelo + projetor encontrados", "en": "Model + projector found"},
    "st.det_poppler": {"pt": "Poppler encontrado", "en": "Poppler found"},
    "st.det_no_server": {"pt": "Nenhum llama-server encontrado. Baixe uma versão do llama.cpp (para AMD: hip-radeon) "
                               "e use Procurar…, ou coloque-o na pasta do programa.",
                         "en": "No llama-server found. Download a llama.cpp release (for AMD: hip-radeon) and use "
                               "Browse…, or place it in the program folder."},
    "st.det_no_model": {"pt": "Nenhum modelo GGUF contendo “{hint}” encontrado.", "en": "No GGUF model containing “{hint}” found."},
    "st.det_no_poppler": {"pt": "Poppler (pdftoppm) não encontrado. Instale-o e use Procurar… para escolher a pasta bin.",
                          "en": "Poppler (pdftoppm) not found. Install it and use Browse… to choose its bin folder."},
    "st.use_selected": {"pt": "Usar selecionados", "en": "Use selected"},
    "st.filled": {"pt": "Caminhos preenchidos — clique em Salvar para mantê-los neste computador.",
                  "en": "Paths filled in — click Save to keep them for this computer."},
    "st.advanced": {"pt": "Avançado", "en": "Advanced"},
    "st.server": {"pt": "Servidor", "en": "Server"},
    "st.server_note": {"pt": "Configurações de hardware são salvas por computador; as de amostragem valem para todos, "
                             "para que as execuções sejam comparáveis.",
                       "en": "Hardware settings are saved per computer; sampling settings are shared by all computers "
                             "so runs stay comparable."},
    "st.port": {"pt": "Porta do servidor", "en": "Server port"},
    "st.gpu": {"pt": "Camadas na GPU (-1 = todas)", "en": "GPU layers (-1 = all)"},
    "st.ctx": {"pt": "Tamanho do contexto (total)", "en": "Context length (total)"},
    "st.slots": {"pt": "Páginas em paralelo", "en": "Pages in parallel"},
    "st.kvu": {"pt": "Compartilhar o contexto entre as páginas (KV unificado)", "en": "Share context across pages (unified KV)"},
    "st.kvu_help": {"pt": "Sem isso o llama-server divide o contexto igualmente entre as páginas paralelas.",
                    "en": "Without it llama-server splits the context evenly between parallel pages."},
    "st.ctx_warn": {"pt": "Cada página pode precisar de ~{need} tokens. Com estes valores use contexto ≥ {min} ou menos páginas em paralelo.",
                    "en": "Each page can need ~{need} tokens. With these values use a context ≥ {min} or fewer pages in parallel."},
    "st.sampling": {"pt": "Geração", "en": "Generation"},
    "st.max_tokens": {"pt": "Máximo de tokens por página", "en": "Max tokens per page"},
    "st.temps": {"pt": "Temperatura por tentativa", "en": "Temperature per attempt"},
    "st.temps_help": {"pt": "Uma tentativa por valor, separados por vírgula. Respostas cortadas ou em loop são repetidas com o próximo valor.",
                      "en": "One attempt per value, comma-separated. Truncated or looping answers are retried with the next value."},
    "st.temps_bad": {"pt": "Valores inválidos — use números entre 0 e 2 separados por vírgula.",
                     "en": "Invalid values — use numbers between 0 and 2 separated by commas."},
    "st.top_p": {"pt": "Top-P", "en": "Top-P"},
    "st.top_k": {"pt": "Top-K", "en": "Top-K"},
    "st.min_p": {"pt": "Min-P", "en": "Min-P"},
    "st.rep": {"pt": "Penalidade de repetição", "en": "Repeat penalty"},
    "st.rep_help": {"pt": "Mantenha 1,0 para OCR: penalidades prejudicam tabelas e números repetidos.",
                    "en": "Keep 1.0 for OCR: penalties damage tables and repeated digits."},
    "st.seed": {"pt": "Semente (-1 = aleatória)", "en": "Seed (-1 = random)"},
    "st.chat_temp": {"pt": "Temperatura do chat", "en": "Chat temperature"},
    "st.pipeline": {"pt": "Pipeline", "en": "Pipeline"},
    "st.img_format": {"pt": "Formato da imagem enviada", "en": "Image format sent"},
    "st.rot_retries": {"pt": "Tentativas extras para corrigir rotação", "en": "Extra attempts for rotation correction"},
    "st.repetition": {"pt": "Detectar loops de repetição", "en": "Detect repetition loops"},
    "st.crop": {"pt": "Recortar figuras pelas coordenadas do modelo", "en": "Crop figures by the model's coordinates"},
    "st.save": {"pt": "Salvar", "en": "Save"},
    "st.save_restart": {"pt": "Salvar e reiniciar servidor", "en": "Save and restart server"},
    "st.saved": {"pt": "Configurações salvas.", "en": "Settings saved."},
    "st.restarting": {"pt": "Reiniciando o servidor…", "en": "Restarting server…"},
    "st.restarted": {"pt": "Salvo e servidor reiniciado.", "en": "Saved and server restarted."},
    "st.save_failed": {"pt": "Não foi possível salvar {file}: {error}", "en": "Could not save {file}: {error}"},
    "st.locked": {"pt": "As configurações ficam bloqueadas durante um processamento.", "en": "Settings are locked while processing."},
    "st.file": {"pt": "Arquivo de configurações: {file} · este computador: {machine}", "en": "Settings file: {file} · this computer: {machine}"},
    "st.others": {"pt": " · outros computadores com perfil salvo: {names}", "en": " · other computers with a saved profile: {names}"},

    # ── Advanced ──────────────────────────────────────────────────────────
    "a.chat": {"pt": "Chat de teste", "en": "Test chat"},
    "a.logs": {"pt": "Registros do servidor", "en": "Server logs"},
    "a.command": {"pt": "Linha de comando do servidor", "en": "Server command line"},
    "a.chat_note": {"pt": "Conversa só em texto com o modelo carregado — útil para testar. Use ① Processar para documentos.",
                    "en": "Text-only chat with the loaded model — useful for testing. Use ① Process for documents."},
    "a.chat_offline": {"pt": "Ligue o servidor para conversar.", "en": "Turn the server on to chat."},
    "a.chat_input": {"pt": "Digite uma mensagem…", "en": "Type a message…"},
    "a.chat_clear": {"pt": "Limpar conversa", "en": "Clear chat"},
    "a.no_logs": {"pt": "Sem registros. Eles aparecem quando este aplicativo inicia o llama-server.",
                  "en": "No logs. They appear when this app starts llama-server."},

    # ── Generic ───────────────────────────────────────────────────────────
    "yes": {"pt": "Sim", "en": "Yes"},
    "no": {"pt": "Não", "en": "No"},
    "time.s": {"pt": "{n} s", "en": "{n} s"},
    "time.min": {"pt": "{n} min", "en": "{n} min"},
    "time.h": {"pt": "{h} h {m:02d} min", "en": "{h} h {m:02d} min"},
}


def _lang() -> str:
    try:
        from config import config
        return config.language if config.language in LANGUAGES else "pt"
    except Exception:
        return "pt"


def t(key: str, **kw) -> str:
    entry = TEXTS.get(key)
    if entry is None:
        return key
    text = entry.get(_lang()) or entry.get("en") or key
    return text.format(**kw) if kw else text


def fmt_duration(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    if s < 90:
        return t("time.s", n=s)
    if s < 3600:
        return t("time.min", n=round(s / 60))
    return t("time.h", h=s // 3600, m=(s % 3600) // 60)
