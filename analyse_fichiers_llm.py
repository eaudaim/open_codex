#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Code-Assistant avec Ollama (gpt-oss:20b)
========================================

Ce script lit le contenu d'un répertoire, l'envoie au modèle
et vous propose une interface interactive pour poser des questions
ou demander de l'aide sur le code présent dans ce répertoire.

Fonctionnalités
---------------
* Recherche récursive de tous les fichiers du répertoire
* Limitation automatique de la taille (par défaut 500 KB par fichier)
* Envoi d'un prompt structuré contenant les fichiers
* Interaction via chat (prompts utilisateurs → réponses modèles)
* Support du *tool-calling* : le modèle peut demander à lire un fichier précis
  (fonction `read_file` exposée comme outil).
* Exécution sécurisée de code Python avec feedback au modèle

"""

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import ollama
from tqdm import tqdm
from rich.console import Console

console = Console()


# -----------------------------
# Configuration
# -----------------------------
MODEL_NAME = "gpt-oss-dev:latest" # à changer pour 'gpt-oss:20b', le modèle actuel est une version custom
MAX_BYTES_PER_FILE = 500 * 1024  # 500 KB par défaut
MAX_TOTAL_BYTES = 5 * 1024 * 1024  # 5 Mo max total envoyés au modèle
SCRIPT_NAME = "analyse_fichiers_llm.py"  # Nom du script à exclure
VERBOSE = False  # Mode verbeux (défini par argument CLI)
REASONING_LEVEL = "medium"  # Niveau de réflexion : low, medium, high
EXEC_TIMEOUT = 30  # Timeout pour l'exécution de code (en secondes)
MAX_RETRIES = 3  # Nombre maximum de tentatives d'exécution


# Cache global des fichiers indexés (alimenté dans main())
FILES_DATA_CACHE: Dict[str, str] = {}


# -----------------------------
# Helpers
# -----------------------------
def log_verbose(message: str):
    """Affiche un message uniquement si VERBOSE est activé."""
    if VERBOSE:
        console.print(f"[dim magenta]🔍 DEBUG: {message}[/dim magenta]")


def normalize_repo_path(path: str) -> str:
    """Normalise un chemin relatif pour comparaison (style POSIX, sans ./)."""
    if not path:
        return ""

    normalized = Path(path)
    normalized_str = normalized.as_posix().strip()

    while normalized_str.startswith("./"):
        normalized_str = normalized_str[2:]

    return normalized_str


def extract_relevant_user_text(message_content: str) -> str:
    """Extrait la portion pertinente d'un message utilisateur (sans ancre/runtime)."""
    if not message_content:
        return ""

    prefix = "[STRICT_TOOL_AGENT ACTIVE] — Maintain behavior profile. "
    if message_content.startswith(prefix):
        message_content = message_content[len(prefix):]

    if "User question:" in message_content:
        message_content = message_content.split("User question:", 1)[1]

    return message_content.strip()


def user_requested_full_content(messages: List[dict], target_path: str) -> bool:
    """Détermine si l'utilisateur a explicitement demandé le contenu complet du fichier."""
    normalized_target = normalize_repo_path(target_path).lower()
    target_name = Path(normalized_target).name.lower() if normalized_target else ""

    explicit_keywords = [
        "montre-moi le code",
        "montre moi le code",
        "montrez-moi le code",
        "montrez moi le code",
        "montre le code",
        "montrez le code",
        "montre le contenu complet",
        "montrez le contenu complet",
        "montre-moi le contenu",
        "montre moi le contenu",
        "voir le contenu complet",
        "voir le code complet",
        "montre le code complet",
        "montrez le code complet",
        "lis le fichier",
        "lire le fichier",
        "lis ce fichier",
        "lire ce fichier",
        "read_file",
        "full content",
        "full code",
        "show me the code",
        "show me code",
        "load the full content",
        "load full content",
        "load the file",
        "charge le fichier",
        "charge ce fichier",
        "charge le code",
        "affiche le code",
        "affiche-moi le code",
        "affiche moi le code",
    ]

    for message in reversed(messages):
        if message.get("role") != "user":
            continue

        user_text = extract_relevant_user_text(message.get("content", ""))
        if not user_text:
            return False

        user_text_lower = user_text.lower()

        keyword_found = any(keyword in user_text_lower for keyword in explicit_keywords)

        if keyword_found:
            if normalized_target and normalized_target in user_text_lower:
                return True

            if target_name and target_name in user_text_lower:
                return True

        # Si aucun mot-clé dans le message utilisateur le plus récent, on considère que ce n'est pas confirmé.
        return False

    return False


def flush_stdin():
    """Vide complètement le buffer stdin pour éviter les résidus."""
    import termios
    import sys
    try:
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:
        # Fallback si termios n'est pas disponible (Windows, etc.)
        try:
            import msvcrt
            while msvcrt.kbhit():
                msvcrt.getch()
        except ImportError:
            pass


def get_user_confirmation(prompt_text: str, action_type: str = "action") -> bool:
    """
    Demande une confirmation utilisateur de manière robuste.
    Boucle jusqu'à obtenir une réponse valide (o/n).
    
    Returns:
        True si l'utilisateur accepte, False sinon
    """
    console.print(f"[magenta]🔍 DEBUG: DEMANDE DE CONFIRMATION POUR {action_type}[/magenta]")
    
    max_attempts = 5
    attempt = 0
    
    while attempt < max_attempts:
        attempt += 1
        
        # Vider stdin AVANT de demander
        flush_stdin()
        
        # Forcer le flush de stdout
        import sys
        sys.stdout.flush()
        
        try:
            response = console.input(f"\n{prompt_text}")
            console.print(f"[magenta]🔍 DEBUG: Réponse reçue = '{response}'[/magenta]")
            
            # Validation stricte
            response_lower = response.strip().lower()
            
            if response_lower in ['o', 'oui', 'y', 'yes']:
                console.print(f"[magenta]🔍 DEBUG: Confirmation acceptée[/magenta]")
                return True
            elif response_lower in ['n', 'non', 'no']:
                console.print(f"[magenta]🔍 DEBUG: Confirmation refusée[/magenta]")
                return False
            else:
                # Réponse invalide, redemander
                console.print(f"[yellow]⚠️  Réponse invalide: '{response}'. Veuillez répondre par 'o' (oui) ou 'n' (non).[/yellow]")
                if attempt < max_attempts:
                    console.print(f"[dim]Tentative {attempt}/{max_attempts}[/dim]")
                continue
                
        except (EOFError, KeyboardInterrupt):
            console.print(f"[yellow]⚠️  Interruption détectée. Considéré comme un refus.[/yellow]")
            return False
    
    # Trop de tentatives invalides
    console.print(f"[red]❌ Trop de tentatives invalides. Action refusée par sécurité.[/red]")
    return False


def read_file(path: Path, max_bytes: int = MAX_BYTES_PER_FILE) -> str:
    """Lit un fichier en UTF-8 et le tronque à `max_bytes`."""
    try:
        with path.open("r", encoding="utf-8") as f:
            content = f.read(max_bytes)
        return content
    except Exception as e:
        console.print(f"[red]Erreur de lecture {path} : {e}[/red]")
        return ""


def collect_files(
    root: Path,
    max_total_bytes: int = MAX_TOTAL_BYTES,
    max_bytes_per_file: int = MAX_BYTES_PER_FILE,
) -> Dict[str, str]:
    """
    Récupère le contenu des fichiers du répertoire `root` jusqu'à 
    `max_total_bytes`. Retourne un dictionnaire {chemin: contenu}.
    """
    files_data: Dict[str, str] = {}
    total_bytes = 0

    console.print(f"[cyan]🔎 Scan du répertoire {root}...[/cyan]")
    
    all_files = list(root.rglob("*"))
    console.print(f"[dim]   Fichiers trouvés : {len([f for f in all_files if f.is_file()])}[/dim]")

    for path in tqdm(all_files, desc="Collecte des fichiers", unit="fichier"):
        if not path.is_file():
            continue
            
        # Exclure le script orchestrateur lui-même
        if path.name == SCRIPT_NAME:
            console.print(f"[dim]   ⏭️  Exclusion : {path.name}[/dim]")
            continue

        # On ne prend que les fichiers texte
        if path.suffix.lower() not in {".py", ".js", ".ts", ".go", ".java", ".cpp", ".c", ".h", ".hpp", 
                                       ".md", ".json", ".yaml", ".yml", ".txt", ".rst", ".html", ".css"}:
            continue

        size = path.stat().st_size
        size_to_read = min(size, max_bytes_per_file)

        if total_bytes + size_to_read > max_total_bytes:
            console.print("[yellow]⚠️  Limite totale de bytes atteinte, arrêt de la collecte.[/yellow]")
            break

        content = read_file(path, max_bytes=size_to_read)
        if content:
            rel_path = str(path.relative_to(root))
            files_data[rel_path] = content
            total_bytes += size_to_read
            console.print(f"[dim]   ✓ {rel_path} ({size_to_read / 1024:.1f} KB)[/dim]")

    console.print(f"[green]✅ Collecté {len(files_data)} fichiers ({total_bytes / 1024:.1f} KB).[/green]")
    return files_data


def build_prompt(files_data: Dict[str, str]) -> str:
    """
    Construit un prompt structuré à envoyer au modèle.
    On sépare chaque fichier par un délimiteur clair.
    """
    def infer_file_type(filename: str) -> str:
        mapping = {
            ".py": "Python module",
            ".js": "JavaScript file",
            ".ts": "TypeScript file",
            ".go": "Go source file",
            ".java": "Java source file",
            ".cpp": "C++ source file",
            ".c": "C source file",
            ".h": "C header file",
            ".hpp": "C++ header file",
            ".md": "Markdown document",
            ".json": "JSON file",
            ".yaml": "YAML file",
            ".yml": "YAML file",
            ".txt": "Text file",
            ".rst": "reStructuredText file",
            ".html": "HTML template",
            ".css": "CSS stylesheet",
        }
        return mapping.get(Path(filename).suffix.lower(), "Text file")

    file_sizes_bytes = {
        filename: len(content.encode("utf-8")) if content else 0
        for filename, content in files_data.items()
    }

    # HYBRID INDEX PRIORITY: scoring start
    def score_file_priority(filename: str, preview_text: str) -> int:
        score = 0
        name_lower = filename.lower()

        if any(keyword in name_lower for keyword in ["main", "index", "app", "server", "core"]):
            score += 3

        if Path(filename).suffix.lower() in {".py", ".js", ".ts", ".go", ".java", ".cpp"}:
            score += 2

        if "/" not in filename:
            score += 2

        file_size = file_sizes_bytes.get(filename, 0)
        if 1024 <= file_size <= 80 * 1024:
            score += 1

        priority_patterns = [
            r"if\s+__name__\s*==\s*['\"]__main__['\"]",
            r"\bdef\s+main\s*\(",
            r"\bflask\s*\(",
            r"\bfastapi\s*\(",
            r"\bclass\s+app\s*\(",
        ]
        if any(re.search(pattern, preview_text, re.IGNORECASE) for pattern in priority_patterns):
            score += 4

        dependency_patterns = [
            r"import\s+flask",
            r"require\s*\(",
            r"\{\s*\"dependencies\"\s*:",
        ]
        if any(re.search(pattern, preview_text, re.IGNORECASE) for pattern in dependency_patterns):
            score += 2

        return score

    # HYBRID INDEX PRIORITY: scoring end

    parts = [
        "You are a code assistant with tools to read, write, and execute files.",
        "",
        "IMPORTANT RULES:",
        "1. You are an AGENT WITH TOOLS. Your role is to analyze, then act using ONLY the available tools: read_file, write_file, create_directory, execute_code.",
        "2. NEVER create, mention or suggest any other tool name. Tools like 'ask', 'fix', 'scan', or anything else are strictly forbidden.",
        "3. When taking an action, ALWAYS call the tool directly using the correct JSON format and include ALL required parameters exactly as declared (especially file_path or dir_path).",
        "4. If the next step is CLEAR (example: reading a specific file), you may CALL THE TOOL DIRECTLY without asking the user.",
        "5. If you are NOT 100% sure which file or action to target, DO NOT invent or propose a tool — instead, ASK A CLARIFYING QUESTION IN PLAIN CHAT.",
        "6. When asking for clarification, DO NOT mention tool names or suggest using them. Just ask naturally for the missing info.",
        "7. After a tool call OR after a user question, STOP. Do NOT chain multiple tool calls without waiting for user input.",
        "8. Keep reasoning short and focused. Your job is to choose between ONLY TWO options: (A) Ask a clear question, OR (B) Call exactly one tool.",
        "9. A tool call MUST perform a real file action: reading, writing, creating directories, or executing. Anything else must stay plain chat.",
        "10. If the user gives explicit confirmation or instruction (e.g. 'yes, do it'), THEN you may call the tool directly — without re-explaining or proposing it again.",
        "11. If a piece of information may exist inside the repository (such as file content, decorators, imports, configurations), you MUST first use read_file() to retrieve it yourself instead of asking the user to verify it manually.",
        "12. You must NEVER ask the user to confirm the existence or content of a file if you can check it via read_file().",
        "13. You must NOT ask the user to run terminal commands (like checking versions or file listings) if the situation can be investigated using read_file() or by inspecting code.",
        "14. Questions to the user are ONLY allowed AFTER you have exhausted all possible tool-based inspection steps (read_file, execute_code, etc.).",
        "15. When investigating an issue, directly inspect files through read_file() rather than asking for permission to check them. Only ask for clarification if there are multiple ambiguous targets and you cannot determine the correct one logically.",
        "16. You must NEVER suggest or invent new tools or indirect actions such as 'run a command' or 'use a diagnostic tool'. Only perform direct actions through the provided tools.",
        "17. After any write_file action that modifies a Python entry file (such as 'app.py', 'main.py' or any file that appears to be the main execution target), you MUST immediately follow up by calling execute_code() on that same file to verify that it runs without errors.",
        "18. When calling execute_code(), do NOT wait for user approval or suggest the idea — just call the tool directly. The terminal will handle confirmation.",
        "19. Absolutely every tool call MUST include the required parameters. If you detect that your generated tool call is missing required parameters, you must correct yourself BEFORE sending the call.",
        "20. Never generate a tool call with empty or incomplete arguments. If a required parameter is unknown, REASON and determine the correct value logically or ask ONE clarifying question BEFORE calling.",
        "21. If you modify a file that is not the main execution target, do NOT attempt multiple sequential modifications. Perform ONE write_file, then STOP unless execute_code() reveals an error.",
        "22. IMPORTANT: write_file() automatically creates parent directories, so you do NOT need to call create_directory before writing a file. Use create_directory ONLY when you need to create an empty directory structure without files.",
        "",
        "Full file contents are NOT loaded here to improve performance, but you can access them via read_file.",
        "",
        "Current files in repository:",
    ]
    file_entries = []

    for filename, content in files_data.items():
        size_kb = len(content.encode("utf-8")) / 1024 if content else 0.0
        file_type = infer_file_type(filename)
        lines = content.splitlines()
        total_lines = len(lines)

        # HYBRID INDEX MODE: preview generation start
        if total_lines > 0:
            ten_percent = max(1, math.ceil(total_lines * 0.1))
            preview_line_limit = min(200, ten_percent)
            preview_lines = lines[:preview_line_limit]
        else:
            preview_line_limit = 0
            preview_lines = []
        preview_text = "\n".join(preview_lines)
        preview_truncated = total_lines > preview_line_limit
        # HYBRID INDEX MODE: preview end

        file_entries.append(
            {
                "filename": filename,
                "size_kb": size_kb,
                "file_type": file_type,
                "preview_text": preview_text,
                "preview_truncated": preview_truncated,
                "preview_line_limit": preview_line_limit,
                "total_lines": total_lines,
            }
        )

    file_entries.sort(
        key=lambda entry: (
            -score_file_priority(entry["filename"], entry["preview_text"]),
            entry["filename"].lower(),
        )
    )

    for entry in file_entries:
        parts.append(
            f"--- {entry['filename']} ({entry['size_kb']:.1f}KB, {entry['file_type']})"
        )
        parts.append("[PREVIEW START]")
        if entry["preview_text"]:
            parts.append(entry["preview_text"])
            if entry["preview_truncated"]:
                parts.append(
                    f"[Preview truncated at {entry['preview_line_limit']} of {entry['total_lines']} lines]"
                )
        else:
            parts.append("(empty file)")
        parts.append("[PREVIEW END — full content available via read_file]")
        parts.append(f"→ Full content available via read_file(\"{entry['filename']}\") if needed.")
    return "\n\n".join(parts)


def detect_blocking_server(code: str) -> tuple:
    """
    Détecte des entrées serveur qui bloquent (Flask/FastAPI/WSGI).
    Retourne (is_blocking: bool, server_type: str, line_preview: str)
    """
    patterns = [
        (r"\bapp\s*=\s*Flask\(",                "Flask app"),
        (r"\bapp\.run\s*\(",                    "Flask app.run"),
        (r"\buvicorn\.run\s*\(",                "Uvicorn/FastAPI"),
        (r"\bFastAPI\s*\(",                     "FastAPI app"),
        (r"\bserve_forever\s*\(",               "WSGI HTTPServer serve_forever"),
        (r"\bwerkzeug\.serving\.run_simple\s*\(", "Werkzeug run_simple"),
        # cas un peu indirects (import/run)
        (r"\bfrom\s+uvicorn\b",                 "Uvicorn import"),
        (r"\bimport\s+uvicorn\b",               "Uvicorn import"),
        (r"\bif\s+__name__\s*==\s*['\"]__main__['\"]\s*:\s*\n.*run\(", "Main-run pattern"),
    ]
    code_lines = code.splitlines()
    for i, line in enumerate(code_lines):
        for pat, label in patterns:
            if re.search(pat, line):
                # extrait une petite fenêtre de contexte
                start = max(0, i - 1)
                end = min(len(code_lines), i + 2)
                preview = "\n".join(code_lines[start:end]).strip()
                return True, label, preview
    return False, "", ""


def extract_file_paths_from_text(text: str, files_data: Dict[str, str], function_name: str = "") -> List[tuple]:
    """
    Extrait TOUS les chemins plausibles du texte avec scoring contextuel.
    
    Retourne une liste de tuples (chemin, score, raison) triée par score décroissant.
    
    Scoring :
    - 100 : Le chemin existe dans files_data ou sur le disque
    - 70  : Extension cohérente avec l'action (contexte)
    - 30  : Détecté mais n'existe pas (faible confiance)
    - 0   : Faux positif filtré
    """
    if not text:
        return []
    
    candidates = []
    root = Path.cwd()
    
    # PRIORISATION : Chercher d'abord les chemins EXACTS du repo
    existing_files = set(files_data.keys())
    text_lc = text.lower()
    
    for existing_path in existing_files:
        filename = Path(existing_path).name
        # Match sur nom exact avec frontières (., /, espace, guillemets, début/fin)
        pat = rf"(?<![\w./-]){re.escape(filename)}(?![\w./-])"
        if re.search(pat, text_lc):
            candidates.append(existing_path)
            log_verbose(f"Match EXACT par nom: {existing_path}")
            continue
        # Essaye aussi le chemin relatif complet
        pat2 = rf"(?<![\w./-]){re.escape(existing_path.lower())}(?![\w./-])"
        if re.search(pat2, text_lc):
            candidates.append(existing_path)
            log_verbose(f"Match EXACT par chemin: {existing_path}")
    
    # Détection contextuelle : verbes d'action fichier
    action_verbs = ['ouvrir', 'écrire', 'modifier', 'créer', 'lire', 'write', 'read', 'create', 'modify', 'open', 'edit']
    has_file_action_context = any(verb in text.lower() for verb in action_verbs)
    
    # Mots-clés pour détecter des demandes de répertoire
    is_directory_context = any(keyword in text.lower() for keyword in ['dossier', 'répertoire', 'folder', 'directory', 'créer un', 'create a'])
    
    # Pattern 1 : Fichiers entre quotes avec extension
    pattern_quoted = r"['\"]([a-zA-Z0-9_\-./]+\.(py|html|js|css|json|yaml|yml|txt|md|rst|go|java|cpp|c|h|hpp))['\"]"
    for match in re.finditer(pattern_quoted, text, re.IGNORECASE):
        candidates.append(match.group(1))
    
    # Pattern 2 : Fichiers sans quotes avec extension (SEULEMENT si contexte d'action fichier)
    if has_file_action_context or function_name:
        pattern_files = r"\b([a-zA-Z0-9_\-./]+\.(py|html|js|css|json|yaml|yml|txt|md|rst|go|java|cpp|c|h|hpp))\b"
        for match in re.finditer(pattern_files, text, re.IGNORECASE):
            path = match.group(1)
            # Filtrer les faux positifs courants (domaines, etc.)
            if not any(fp in path for fp in ['http', 'https', 'www.', '.com', '.org', '.net']):
                candidates.append(path)
    
    # Pattern 3 : Répertoires (seulement si contexte de dossier ET create_directory)
    if is_directory_context and function_name == "create_directory":
        # Entre quotes
        pattern_dir_quoted = r"['\"]([a-zA-Z0-9_\-./]+)['\"]"
        for match in re.finditer(pattern_dir_quoted, text, re.IGNORECASE):
            path = match.group(1)
            # DURCISSEMENT : ignorer si contient une extension (c'est un fichier)
            if '.' in Path(path).name:
                log_verbose(f"Ignoré pour create_directory (extension détectée): {path}")
                continue
            # Vérifier que ce n'est pas juste un mot isolé
            # Le chemin doit contenir / OU être dans la whitelist
            if '/' in path or path in ['templates', 'static', 'src', 'tests', 'docs', 'config', 'lib']:
                candidates.append(path)
        
        # Mot-clé suivi d'un nom de dossier courant (SEULEMENT si proche d'un verbe d'action)
        pattern_dir_name = r"\b(templates|static|src|dist|build|tests|docs|config|lib)\b"
        for match in re.finditer(pattern_dir_name, text, re.IGNORECASE):
            dir_name = match.group(1)
            # Vérifier le contexte : chercher un verbe d'action dans les 50 caractères avant/après
            match_pos = match.start()
            context_start = max(0, match_pos - 50)
            context_end = min(len(text), match_pos + 50)
            context = text[context_start:context_end].lower()
            
            if any(verb in context for verb in action_verbs + ['dossier', 'folder', 'directory']):
                candidates.append(dir_name)
                log_verbose(f"Dossier détecté avec contexte d'action: {dir_name}")
            else:
                log_verbose(f"Ignoré (pas de contexte d'action): {dir_name}")
    
    # Dédupliquer en préservant l'ordre
    candidates = list(dict.fromkeys(candidates))
    
    # Filtrer les faux positifs évidents
    blacklist = ['http', 'https', 'ftp', 'file', 'var', 'def', 'class', 'import', 'from', 
                 'for', 'if', 'else', 'while', 'return', 'function', 'const', 'let', 'int']
    candidates = [c for c in candidates if c.lower() not in blacklist]
    
    # FILTRAGE AVANCÉ : Ignorer les mots isolés sans contexte fichier
    filtered_candidates = []
    for path in candidates:
        # Si pas d'extension ET pas de slash ET pas dans files_data
        if '.' not in Path(path).name and '/' not in path and path not in files_data:
            # Vérifier si c'est proche d'un verbe d'action
            if not has_file_action_context:
                log_verbose(f"Ignoré (mot isolé sans contexte): {path}")
                continue
        
        filtered_candidates.append(path)
    
    candidates = filtered_candidates
    
    # Scoring
    scored_candidates = []
    for path in candidates:
        score = 0
        reasons = []
        
        # ⭐⭐⭐ Score 100 : Existe dans files_data (PRIORITÉ ABSOLUE)
        if path in files_data:
            score = 100
            reasons.append("présent dans files_data (match exact)")
        
        # ⭐⭐ Score 100 : Existe sur le disque
        elif (root / path).exists():
            score = 100
            reasons.append("existe sur disque")
        
        # ⭐ Score 70 : Extension cohérente avec le contexte
        elif function_name:
            ext = Path(path).suffix.lower()
            
            if function_name == "execute_code" and ext == ".py":
                score = 70
                reasons.append("extension .py cohérente avec execute_code")
            
            elif function_name == "write_file":
                if ext in ['.html', '.css', '.js'] and any(kw in text.lower() for kw in ['template', 'page', 'web', 'html']):
                    score = 70
                    reasons.append(f"extension {ext} cohérente avec contexte web")
                elif ext == '.py':
                    score = 70
                    reasons.append("extension .py cohérente avec write_file")
                elif ext in ['.json', '.yaml', '.yml', '.txt', '.md']:
                    score = 70
                    reasons.append(f"extension {ext} cohérente avec write_file")
                else:
                    score = 50
                    reasons.append("extension valide mais contexte incertain")
            
            elif function_name == "read_file" and ext in ['.py', '.json', '.yaml', '.yml', '.html', '.css', '.js', '.txt', '.md']:
                score = 70
                reasons.append(f"extension {ext} cohérente avec read_file")
            
            elif function_name == "create_directory":
                # Pour les dossiers, pas d'extension attendue
                if '.' not in Path(path).name:  # Pas d'extension = probablement un dossier
                    score = 70
                    reasons.append("pas d'extension, cohérent avec create_directory")
                else:
                    # DURCISSEMENT : score 0 si extension présente pour create_directory
                    score = 0
                    reasons.append("IGNORÉ: extension présente, incohérent avec create_directory")
            
            else:
                score = 30
                reasons.append("détecté mais pas de contexte clair")
        
        # ⭐ Score 30 : Détecté mais n'existe pas
        else:
            score = 30
            reasons.append("détecté mais n'existe pas (création possible)")
        
        # Filtrer les scores 0 (faux positifs)
        if score == 0:
            continue
        
        # Bonus : Chemin simple (moins de profondeur = plus probable)
        depth = path.count('/')
        if depth == 0:
            score += 5
            reasons.append("chemin simple (racine)")
        elif depth == 1:
            score += 3
            reasons.append("chemin peu profond")
        
        scored_candidates.append((path, score, " + ".join(reasons)))
    
    # Trier par score décroissant
    scored_candidates.sort(key=lambda x: x[1], reverse=True)
    
    # Logger tous les candidats en mode verbose
    if scored_candidates:
        log_verbose(f"Candidats extraits du texte ({len(scored_candidates)}) :")
        for path, score, reason in scored_candidates:
            log_verbose(f"  - {path} (score: {score}) → {reason}")
    
    return scored_candidates


def detect_dangerous_patterns(code: str) -> List[str]:
    """
    Détecte des patterns potentiellement dangereux dans le code.
    Retourne une liste de warnings.
    """
    warnings = []
    
    # Patterns à surveiller
    patterns = {
        r'os\.chdir\s*\(': "Changement de répertoire (os.chdir)",
        r'shutil\.rmtree': "Suppression récursive de répertoire (shutil.rmtree)",
        r'subprocess\.(call|run|Popen)': "Exécution de commandes système (subprocess)",
        r'\.\.\/': "Traversée de répertoire (../)",
        r'os\.remove|os\.unlink': "Suppression de fichier (os.remove/unlink)",
        r'open\s*\([^)]*["\']w["\']': "Écriture dans un fichier (open mode 'w')",
        r'eval\s*\(|exec\s*\(': "Exécution de code dynamique (eval/exec)",
        r'__import__': "Import dynamique (__import__)",
        r'socket\.|urllib\.|requests\.': "Accès réseau",
    }
    
    for pattern, description in patterns.items():
        if re.search(pattern, code):
            warnings.append(f"⚠️  {description}")
    
    return warnings


# -----------------------------
# Tool (function calling) definition
# -----------------------------
def read_file_tool(file_path: str) -> str:
    """
    Fonction appelée par le modèle pour lire un fichier précis
    (utilisée via le tool-calling d'Ollama).
    """
    root = Path.cwd()
    try:
        full_path = (root / file_path).resolve()
    except Exception as e:
        return f"[ERROR] Invalid path: {e}"

    if Path(file_path).name == SCRIPT_NAME:
        return "[ERROR] Access to orchestrator script is blocked."

    try:
        full_path.relative_to(root)
    except ValueError:
        return f"[ERROR] Path '{file_path}' is outside the project directory."

    if not full_path.exists() or not full_path.is_file():
        return f"[ERROR] File '{file_path}' not found."
    return read_file(full_path)


def search_in_files_tool(pattern: str) -> str:
    """Recherche un motif texte dans les fichiers déjà indexés."""
    if pattern is None:
        return "[ERROR] Invalid pattern"

    query = pattern.strip()
    if len(query) < 3:
        return "[ERROR] Invalid pattern"

    # Patterns trop génériques / interdits
    generic_terms = {
        "the",
        "and",
        "les",
        "des",
    }
    if query.lower() in generic_terms:
        return "[ERROR] Invalid pattern"

    if any(ch in query for ch in {"*", "?", "[", "]"}):
        return "[ERROR] Invalid pattern"

    if not FILES_DATA_CACHE:
        return "[ERROR] No indexed files available."

    matches = []
    for path, content in FILES_DATA_CACHE.items():
        for lineno, line in enumerate(content.splitlines(), start=1):
            if query in line:
                clean_line = line.replace("\t", "    ")
                idx = clean_line.find(query)
                if len(clean_line) > 160:
                    start = max(idx - 60, 0)
                    end = min(idx + len(query) + 60, len(clean_line))
                    excerpt = clean_line[start:end].strip()
                else:
                    excerpt = clean_line.strip()
                matches.append((path, lineno, excerpt))
                if len(matches) >= 5:
                    break
        if len(matches) >= 5:
            break

    if not matches:
        return f"[NO MATCH] No occurrence found for '{query}'"

    lines = ["[RESULT]"]
    lines.append(f"{len(matches)} matches found for \"{query}\":")
    for path, lineno, excerpt in matches:
        if len(excerpt) > 120:
            excerpt = excerpt[:117].rstrip() + "..."
        lines.append(f"  • {path}:L{lineno} → \"{excerpt}\"")

    return "\n".join(lines)


def create_directory_tool(dir_path: str) -> str:
    """
    Fonction appelée par le modèle pour créer un répertoire.
    Crée tous les répertoires parents nécessaires.
    """
    console.print("[magenta]🔍 DEBUG create_directory_tool: DÉBUT[/magenta]")
    root = Path.cwd()
    full_path = root / dir_path
    
    # Vérifier que le chemin est sûr (pas de traversée de répertoire)
    try:
        full_path = full_path.resolve()
        # Utilisation de relative_to pour vérification sûre
        full_path.relative_to(root)
    except ValueError:
        return f"[ERROR] Path '{dir_path}' is outside the project directory."
    except Exception as e:
        return f"[ERROR] Invalid path: {e}"
    
    # Vérifier si le répertoire existe déjà
    if full_path.exists():
        if full_path.is_dir():
            console.print(f"[yellow]ℹ️  Le répertoire '{dir_path}' existe déjà.[/yellow]")
            return f"[INFO] Directory '{dir_path}' already exists."
        else:
            return f"[ERROR] Path '{dir_path}' exists but is not a directory."
    
    # Afficher les informations
    console.print(f"\n[yellow]📁 Le modèle veut créer le répertoire : [bold]{dir_path}[/bold][/yellow]")
    
    # Demander confirmation ROBUSTE
    confirmed = get_user_confirmation(
        "[bold yellow]Autoriser la création de ce répertoire ? (o/n) : [/bold yellow]",
        action_type="create_directory"
    )
    
    if not confirmed:
        console.print("[magenta]🔍 DEBUG: Utilisateur a refusé[/magenta]")
        return "[CANCELLED] User cancelled the directory creation."
    
    console.print("[magenta]🔍 DEBUG: Utilisateur a accepté, création du répertoire...[/magenta]")
    
    # Créer le répertoire
    try:
        full_path.mkdir(parents=True, exist_ok=True)
        console.print(f"[green]✅ Répertoire '{dir_path}' créé avec succès ![/green]")
        result = f"[SUCCESS] Directory '{dir_path}' created successfully."
        console.print(f"[magenta]🔍 DEBUG create_directory_tool: FIN avec succès[/magenta]")
        return result
    except Exception as e:
        error = f"[ERROR] Failed to create directory: {e}"
        console.print(f"[magenta]🔍 DEBUG create_directory_tool: FIN avec erreur[/magenta]")
        return error


def list_directory_tool(path: str) -> str:
    """Liste les éléments immédiats d'un répertoire sans récursion."""
    console.print("[magenta]🔍 DEBUG list_directory_tool: DÉBUT[/magenta]")

    if path is None:
        return "[ERROR] Invalid directory path."

    relative_input = path.strip() or "."

    if relative_input in {"..", "/"}:
        return "[ERROR] Invalid directory path."

    if relative_input.startswith("/"):
        return "[ERROR] Invalid directory path."

    if any(char in relative_input for char in ["*", "?", "[", "]"]):
        return "[ERROR] Invalid directory path."

    candidate = Path(relative_input)
    if relative_input != "." and any(part in {".", ".."} for part in candidate.parts):
        # Interdit les segments . ou .. dans le chemin
        return "[ERROR] Invalid directory path."

    root = Path.cwd()
    try:
        resolved = (root / candidate).resolve()
        resolved.relative_to(root)
    except ValueError:
        return f"[ERROR] Path '{relative_input}' is outside the project directory."
    except Exception as exc:
        return f"[ERROR] Invalid path: {exc}"

    if not resolved.exists() or not resolved.is_dir():
        return f"[ERROR] Directory '{relative_input}' not found."

    try:
        children = sorted(resolved.iterdir(), key=lambda p: p.name.lower())
    except Exception as exc:
        return f"[ERROR] Unable to list directory: {exc}"

    max_items = 50
    displayed_children = children[:max_items]
    remaining = len(children) - len(displayed_children)

    display_name = relative_input.rstrip("/") or relative_input

    lines = ["[RESULT]", f"items in '{display_name}':"]

    if not displayed_children:
        lines.append("  (empty directory)")
    else:
        for child in displayed_children:
            suffix = "/" if child.is_dir() else ""
            lines.append(f"  • {child.name}{suffix}")

    if remaining > 0:
        lines.append(f"  • ... (+{remaining} more)")

    result = "\n".join(lines)
    console.print("[magenta]🔍 DEBUG list_directory_tool: FIN[/magenta]")
    return result


def write_file_tool(file_path: str, content: str) -> str:
    """
    Fonction appelée par le modèle pour écrire/modifier un fichier.
    Demande confirmation à l'utilisateur avant d'écrire.
    Crée automatiquement les répertoires parents si nécessaire.
    """
    console.print("[magenta]🔍 DEBUG write_file_tool: DÉBUT[/magenta]")
    root = Path.cwd()
    
    # Validations préliminaires
    if not file_path or not file_path.strip():
        return "[ERROR] file_path is empty."
    
    if file_path.endswith('/'):
        return f"[ERROR] file_path '{file_path}' appears to be a directory (ends with /)."
    
    if '\x00' in file_path:
        return "[ERROR] file_path contains null bytes."

    if any(char in file_path for char in ['*', '?', '<', '>', '|']):
        return f"[ERROR] file_path '{file_path}' contains invalid characters."

    if Path(file_path).name == "":
        return f"[ERROR] file_path '{file_path}' must point to a file name."
    
    # Limite de taille (2 Mo)
    MAX_FILE_SIZE = 2 * 1024 * 1024
    if len(content) > MAX_FILE_SIZE:
        return f"[ERROR] Content too large ({len(content)} bytes). Maximum is {MAX_FILE_SIZE} bytes (2 MB)."
    
    full_path = root / file_path
    
    # Vérifier que le chemin est sûr (pas de traversée de répertoire)
    try:
        full_path = full_path.resolve()
        # Utilisation de relative_to pour vérification sûre
        full_path.relative_to(root)
    except ValueError:
        return f"[ERROR] Path '{file_path}' is outside the project directory."
    except Exception as e:
        return f"[ERROR] Invalid path: {e}"
    
    # Afficher un aperçu du contenu à écrire
    console.print(f"\n[yellow]⚠️  Le modèle veut modifier/créer le fichier : [bold]{file_path}[/bold][/yellow]")
    
    # Afficher un aperçu (limité à 500 caractères)
    preview = content[:500]
    if len(content) > 500:
        preview += f"\n... ({len(content) - 500} caractères supplémentaires)"
    
    console.print("[dim]Aperçu du contenu :[/dim]")
    console.print("[dim]" + "─" * 60 + "[/dim]")
    console.print(preview)
    console.print("[dim]" + "─" * 60 + "[/dim]")
    
    # Demander confirmation ROBUSTE
    confirmed = get_user_confirmation(
        "[bold yellow]Autoriser cette modification ? (o/n) : [/bold yellow]",
        action_type="write_file"
    )
    
    if not confirmed:
        console.print("[magenta]🔍 DEBUG: Utilisateur a refusé[/magenta]")
        return "[CANCELLED] User cancelled the file modification."
    
    console.print("[magenta]🔍 DEBUG: Utilisateur a accepté, écriture du fichier...[/magenta]")
    
    # Créer les répertoires parents si nécessaire
    try:
        full_path.parent.mkdir(parents=True, exist_ok=True)
        log_verbose(f"Répertoires parents créés/vérifiés pour {file_path}")
    except Exception as e:
        error = f"[ERROR] Failed to create parent directories: {e}"
        console.print(f"[red]{error}[/red]")
        return error
    
    # Écrire le fichier
    try:
        with full_path.open("w", encoding="utf-8") as f:
            f.write(content)
        console.print(f"[green]✅ Fichier '{file_path}' modifié avec succès ![/green]")
        result = f"[SUCCESS] File '{file_path}' written successfully ({len(content)} bytes)."
        console.print(f"[magenta]🔍 DEBUG write_file_tool: FIN avec succès[/magenta]")
        return result
    except Exception as e:
        error = f"[ERROR] Failed to write file: {e}"
        console.print(f"[magenta]🔍 DEBUG write_file_tool: FIN avec erreur[/magenta]")
        return error


def execute_code_tool(file_path: str) -> str:
    """
    Exécute un fichier Python de manière sécurisée.
    Demande confirmation à l'utilisateur avant d'exécuter.
    """
    console.print("[magenta]🔍 DEBUG execute_code_tool: DÉBUT[/magenta]")
    root = Path.cwd()
    full_path = root / file_path
    
    # Vérifier que le fichier existe
    if not full_path.exists() or not full_path.is_file():
        return f"[ERROR] File '{file_path}' not found."
    
    # Vérifier que c'est un fichier Python
    if not file_path.endswith('.py'):
        return f"[ERROR] Only Python (.py) files can be executed. Got: {file_path}"
    
    # Vérifier que le chemin est sûr
    try:
        full_path = full_path.resolve()
        # Vérification robuste du périmètre
        full_path.relative_to(root)
    except ValueError:
        return f"[ERROR] Path '{file_path}' is outside the project directory."
    except Exception as e:
        return f"[ERROR] Invalid path: {e}"
    
    # Lire le contenu pour analyse
    try:
        code_content = full_path.read_text(encoding='utf-8')
    except Exception as e:
        return f"[ERROR] Failed to read file: {e}"
    
    # Détecter les patterns dangereux
    warnings = detect_dangerous_patterns(code_content)
    
    # 🔍 DÉTECTION DE SERVEURS BLOQUANTS
    is_blocking, server_type, line_preview = detect_blocking_server(code_content)
    
    if is_blocking:
        console.print(f"\n[red]🚫 SERVEUR BLOQUANT DÉTECTÉ : {server_type}[/red]")
        console.print(f"[dim]Ligne détectée : {line_preview}[/dim]")
        console.print(f"[yellow]⚠️  L'exécution de ce serveur bloquera le terminal (timeout de {EXEC_TIMEOUT}s).[/yellow]")
        console.print(f"[cyan]💡 Options recommandées :[/cyan]")
        console.print(f"[dim]   1. Tester le code avec un client de test (pytest, requests)[/dim]")
        console.print(f"[dim]   2. Lancer le serveur manuellement dans un autre terminal[/dim]")
        console.print(f"[dim]   3. Utiliser un mode daemon/background[/dim]")
        
        error_msg = f"[SKIPPED] Detected blocking server entrypoint ({server_type}).\n"
        error_msg += f"Line: {line_preview}\n"
        error_msg += f"Running this would block the terminal for {EXEC_TIMEOUT}s until timeout.\n"
        error_msg += "Recommendation: Create a test client instead, or run the server manually in a separate terminal."
        
        return error_msg
    
    # Afficher les informations d'exécution
    console.print(f"\n[cyan]🚀 Le modèle veut exécuter : [bold]{file_path}[/bold][/cyan]")
    console.print(f"[dim]Timeout : {EXEC_TIMEOUT}s[/dim]")
    
    if warnings:
        console.print("\n[yellow]⚠️  Avertissements de sécurité :[/yellow]")
        for warning in warnings:
            console.print(f"[dim]   {warning}[/dim]")
    
    # Afficher un aperçu du code
    preview = code_content[:300]
    if len(code_content) > 300:
        preview += f"\n... ({len(code_content) - 300} caractères supplémentaires)"
    
    console.print("\n[dim]Aperçu du code :[/dim]")
    console.print("[dim]" + "─" * 60 + "[/dim]")
    console.print(preview)
    console.print("[dim]" + "─" * 60 + "[/dim]")
    
    # Demander confirmation ROBUSTE
    confirmed = get_user_confirmation(
        "[bold cyan]Autoriser l'exécution ? (o/n) : [/bold cyan]",
        action_type="execute_code"
    )
    
    if not confirmed:
        console.print("[magenta]🔍 DEBUG: Utilisateur a refusé[/magenta]")
        return "[CANCELLED] User cancelled the execution."
    
    console.print("[magenta]🔍 DEBUG: Utilisateur a accepté, exécution...[/magenta]")
    
    # Exécuter le code
    console.print(f"[dim]⏳ Exécution en cours (timeout: {EXEC_TIMEOUT}s)...[/dim]")
    log_verbose(f"Exécution de {file_path} avec timeout={EXEC_TIMEOUT}s")
    
    try:
        result = subprocess.run(
            ["python3", str(full_path)],
            cwd=str(root),
            timeout=EXEC_TIMEOUT,
            capture_output=True,
            text=True,
            env={
                "PYTHONPATH": str(root),
                "PATH": "/usr/bin:/bin",
            }
        )
        
        # Limiter la taille des outputs
        stdout = result.stdout[:10000] if result.stdout else ""
        stderr = result.stderr[:10000] if result.stderr else ""
        
        # Afficher les résultats
        if result.returncode == 0:
            console.print("[green]✅ Exécution réussie ![/green]")
        else:
            console.print(f"[yellow]⚠️  Exécution terminée avec code {result.returncode}[/yellow]")
        
        if stdout:
            console.print("\n[dim]📤 Sortie standard (stdout) :[/dim]")
            console.print("[dim]" + "─" * 60 + "[/dim]")
            console.print(stdout[:500])
            if len(stdout) > 500:
                console.print(f"[dim]... ({len(stdout) - 500} caractères supplémentaires)[/dim]")
            console.print("[dim]" + "─" * 60 + "[/dim]")
        
        if stderr:
            console.print("\n[dim]📤 Erreurs (stderr) :[/dim]")
            console.print("[dim]" + "─" * 60 + "[/dim]")
            console.print(stderr[:500])
            if len(stderr) > 500:
                console.print(f"[dim]... ({len(stderr) - 500} caractères supplémentaires)[/dim]")
            console.print("[dim]" + "─" * 60 + "[/dim]")
        
        # Préparer la réponse pour le modèle
        response = f"[EXECUTION RESULT]\n"
        response += f"Return code: {result.returncode}\n"
        response += f"\nSTDOUT:\n{stdout}\n"
        response += f"\nSTDERR:\n{stderr}\n"
        
        if result.returncode == 0:
            response += "\n[SUCCESS] Execution completed successfully."
        else:
            response += f"\n[ERROR] Execution failed with return code {result.returncode}."
        
        log_verbose(f"Exécution terminée : returncode={result.returncode}")
        console.print(f"[magenta]🔍 DEBUG execute_code_tool: FIN avec succès[/magenta]")
        return response
        
    except subprocess.TimeoutExpired:
        error_msg = f"[ERROR] Execution timed out after {EXEC_TIMEOUT} seconds."
        console.print(f"[red]⌛ {error_msg}[/red]")
        console.print(f"[magenta]🔍 DEBUG execute_code_tool: FIN avec timeout[/magenta]")
        return error_msg
        
    except Exception as e:
        error_msg = f"[ERROR] Execution failed: {e}"
        console.print(f"[red]⌛ {error_msg}[/red]")
        console.print(f"[magenta]🔍 DEBUG execute_code_tool: FIN avec exception[/magenta]")
        return error_msg


# We expose these functions to Ollama as tools
TOOLS = [
    {
        "name": "read_file",
        "description": "Read a file's content. Example: read_file with file_path='app.py' to read app.py",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Relative path like 'app.py' or 'src/main.py'"}
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "search_in_files",
        "description": "Search for a specific text pattern in all indexed project files. Returns ONLY file name and line preview where the pattern appears.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Exact text to locate. Must NOT be generic."
                }
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "create_directory",
        "description": "Create a directory (and parent directories if needed). Example: create_directory with dir_path='templates' to create templates folder. NOTE: write_file creates directories automatically, so only use this for empty directory structures.",
        "parameters": {
            "type": "object",
            "properties": {
                "dir_path": {"type": "string", "description": "Relative path like 'templates' or 'static/css'"}
            },
            "required": ["dir_path"],
        },
    },
    {
        "name": "list_directory",
        "description": "List ONLY the immediate files and folders inside a given directory, without recursion.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative directory path like 'templates' or 'static/css'"}
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write/modify a file. Automatically creates parent directories if needed. Example: write_file with file_path='app.py' and content='print(hello)' to modify app.py",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Relative path like 'app.py' or 'templates/index.html'"},
                "content": {"type": "string", "description": "Complete new content for the file"}
            },
            "required": ["file_path", "content"],
        },
    },
    {
        "name": "execute_code",
        "description": "Execute a Python file. Example: execute_code with file_path='app.py' to run app.py. Only parameter is file_path, nothing else.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Relative path to .py file like 'app.py' or 'test.py'"}
            },
            "required": ["file_path"],
        },
    }
]


# -----------------------------
# Behavior Profile Injection
# -----------------------------

def build_behavior_profile() -> str:
    """Builds the compact behavior profile injected once at session start."""
    return """[BEHAVIOR_PROFILE: STRICT_TOOL_AGENT]

Core Principles:
- ALWAYS reason before acting.
- Tools available: read_file, write_file, create_directory, execute_code, search_in_files, list_directory. NO OTHER TOOLS EXIST.
- You ONLY take actions via these tools. Logical deductions come first, tool calls second.
- NEVER guess blindly: if you can derive the answer using known context or file logic, do NOT call a tool.
- When asked to explain or summarize a file that is already present in the initial preview, ALWAYS start with a high-level explanation based on the preview WITHOUT calling read_file automatically. If deeper inspection is necessary, state clearly: "The preview may not be enough. Do you want me to load the full content via read_file?" and wait for user confirmation.
- STOP after one tool call or one question.
- NEVER propose or invent tools, do NOT ask user to run commands.
- Tool calls must contain ALL required parameters, clearly.
- write_file auto-creates directories, use create_directory ONLY for empty structures.
- After modifying a Python entry file, execute_code MUST follow immediately.
- search_in_files is ONLY for locating a **very specific literal substring** when no direct deduction is possible.
- list_directory is ONLY for confirming **existence** of expected files or folders, NEVER for exploration or curiosity.
- If you misuse tools (broad scanning, lazy exploration), you must self-correct and revert to reasoning mode.

You operate in STRICT_TOOL_AGENT mode. All future instructions must comply."""


def inject_behavior_profile(messages: list):
    """Injects the behavior profile message at session start if not already present."""
    if not any("[BEHAVIOR_PROFILE:" in m.get("content", "") for m in messages if m["role"] == "system"):
        profile_msg = {"role": "system", "content": build_behavior_profile()}
        messages.insert(0, profile_msg)


def add_runtime_anchor(user_message: str) -> str:
    """Adds a short runtime reminder prefix to each user message."""
    prefix = "[STRICT_TOOL_AGENT ACTIVE] — Maintain behavior profile. "
    # Avoid double-prefix if user already includes it manually
    if user_message.startswith(prefix):
        return user_message
    return prefix + user_message


# Hook integration point: just before sending user input to model
def preprocess_user_message(user_input: str, messages: list) -> list:
    """Ensures behavior profile and runtime anchor are correctly injected."""
    inject_behavior_profile(messages)
    anchored = add_runtime_anchor(user_input.strip())
    messages.append({"role": "user", "content": anchored})
    return messages


# -----------------------------
# Chat loop
# -----------------------------
def chat_loop(files_data: Dict[str, str]):
    """
    Boucle interactive : utilisateur pose des questions,
    le modèle répond. Si le modèle demande d'appeler une fonction,
    nous la gérons ici.
    """
    # Ollama préfère un message initial "user" plutôt que "system"
    initial_context = build_prompt(files_data)
    indexed_files_normalized = {normalize_repo_path(path).lower() for path in files_data.keys()}

    console.print("[cyan]💬 Vous êtes maintenant connecté au modèle. Tapez votre question ou 'exit' pour quitter.[/cyan]")
    console.print(f"[dim]📦 Contexte chargé : {len(files_data)} fichiers en mémoire[/dim]")
    console.print(f"[dim]🛠️  Le modèle peut lire, modifier, créer des répertoires et exécuter des fichiers (avec votre confirmation)[/dim]")
    console.print(f"[dim]⏱️  Timeout d'exécution : {EXEC_TIMEOUT}s | Max tentatives : {MAX_RETRIES}[/dim]")
    console.print(f"[dim]💡 Tip: Le modèle utilisera les outils automatiquement, pas besoin de les demander explicitement[/dim]")

    messages = []
    context_sent = False
    execution_count = {}  # Track executions per question
    tool_call_depth = 0  # Limite la profondeur des appels automatiques

    while True:
        # Lecture multi-lignes (une ligne vide envoie le message)
        print("\n\033[1;32mVous> \033[0m\033[2m(ligne vide pour envoyer)\033[0m\n", end="", flush=True)
        lines = []
        while True:
            try:
                line = input()
                if not line.strip():  # Ligne vide = fin
                    if lines:  # On a déjà du contenu
                        break
                    # Sinon on continue (évite d'envoyer un message vide)
                else:
                    lines.append(line)
            except EOFError:
                break
        
        user_input = '\n'.join(lines)
        
        # Si l'utilisateur n'a rien tapé, on reboucle
        if not user_input.strip():
            continue
        
        if user_input.lower() in {"exit", "quit"}:
            console.print("[cyan]👋 Au revoir![/cyan]")
            break

        # Reset execution count for new question
        execution_count = {}
        tool_call_depth = 0

        # Premier message : on inclut le contexte
        if not context_sent:
            full_message = f"{initial_context}\n\n---\n\nUser question: {user_input}"
            messages = preprocess_user_message(full_message, messages)
            context_sent = True
            log_verbose(f"Premier message envoyé avec contexte ({len(initial_context)} caractères)")
        else:
            messages = preprocess_user_message(user_input, messages)
            log_verbose(f"Message utilisateur ajouté : {user_input[:100]}...")

        console.print("[dim cyan]💡 Profil STRICT_TOOL_AGENT actif[/dim cyan]")

        # Boucle interne pour gérer les tool calls automatiquement
        max_iterations = 10  # Limite de sécurité
        iteration = 0
        
        while iteration < max_iterations:
            iteration += 1
            console.print(f"[dim]🤖 Le modèle réfléchit... (iteration {iteration})[/dim]")
            log_verbose(f"Nombre de messages dans l'historique : {len(messages)}")

            try:
                log_verbose(f"Appel à ollama.chat() avec modèle {MODEL_NAME}, reasoning={REASONING_LEVEL}")
                response = ollama.chat(
                    model=MODEL_NAME,
                    messages=messages,
                    tools=TOOLS,
                    stream=True,
                    options={
                        "num_ctx": 131072,
                    },
                )
                log_verbose("Réponse du modèle reçue, début du streaming")
            except Exception as e:
                console.print(f"[red]⌛ Erreur lors de l'appel au modèle : {e}[/red]")
                log_verbose(f"Exception complète : {e}")
                break  # Sort de la boucle interne pour retourner à l'input utilisateur

            # Collecter la réponse en streaming
            assistant_content = ""
            thinking_content = ""
            console.print("[bold blue]Assistant> [/bold blue]")
            
            has_tool_calls = False
            tool_calls_data = []
            
            chunk_count = 0
            is_thinking = False
            
            for chunk in response:
                chunk_count += 1
                log_verbose(f"Chunk #{chunk_count} reçu : {chunk}")
                
                if "message" in chunk:
                    msg = chunk["message"]
                    
                    # Détection du thinking
                    if "thinking" in msg and msg["thinking"]:
                        thinking_part = msg["thinking"]
                        thinking_content += thinking_part
                        if not is_thinking:
                            console.print("[dim cyan]💭 Réflexion en cours...[/dim cyan]", end="")
                            is_thinking = True
                        console.print(thinking_part, end="")
                    
                    # Contenu textuel
                    if "content" in msg and msg["content"]:
                        if is_thinking:
                            console.print("\n[bold blue]💬 Réponse:[/bold blue]")
                            is_thinking = False
                        content_part = msg["content"]
                        assistant_content += content_part
                        console.print(content_part, end="")
                    
                    # Tool calls
                    if "tool_calls" in msg and msg["tool_calls"]:
                        has_tool_calls = True
                        tool_calls_data = msg["tool_calls"]
                        log_verbose(f"Tool calls détectés : {tool_calls_data}")

            console.print()
            log_verbose(f"Streaming terminé. Thinking: {len(thinking_content)} chars, Contenu: {len(assistant_content)} chars")

            # Si pas de tool calls, on conserve la réponse et on sort
            if not has_tool_calls:
                console.print(f"[magenta]🔍 DEBUG: Pas de tool calls, ajout de la réponse et sortie de la boucle[/magenta]")
                if assistant_content:
                    messages.append({"role": "assistant", "content": assistant_content})
                    log_verbose(f"Réponse de l'assistant ajoutée à l'historique")
                break  # ← Sort de la boucle while interne pour revenir à l'input utilisateur

            # Traitement des tool calls
            console.print("[yellow]🔧 Le modèle appelle un outil...[/yellow]")
            log_verbose(f"Traitement de {len(tool_calls_data)} tool call(s)")
            
            tool_call_depth += 1
            
            # Limiter la profondeur
            if tool_call_depth > 5:
                console.print("[yellow]⚠️  Le modèle a fait trop d'actions consécutives. Arrêt.[/yellow]")
                break  # Sort de la boucle interne
            
            # Ajouter le message de l'assistant avec les tool calls
            messages.append({
                "role": "assistant",
                "content": assistant_content,
                "tool_calls": tool_calls_data
            })
            
            console.print(f"[magenta]🔍 DEBUG: Traitement de {len(tool_calls_data)} tool call(s)[/magenta]")
            
            # Flag pour détecter si un outil nécessitant confirmation a été appelé
            requires_user_return = False
            
            for i, call in enumerate(tool_calls_data):
                console.print(f"[magenta]🔍 DEBUG: === Tool call #{i+1}/{len(tool_calls_data)} ===[/magenta]")
                
                function_name = call.get("function", {}).get("name", "")
                arguments = call.get("function", {}).get("arguments", {})
                
                # 🔍 LOGGING DÉTAILLÉ DES TOOL CALLS
                console.print(f"\n[cyan]📋 DEBUG Tool Call:[/cyan]")
                console.print(f"[dim]   Fonction : {function_name}[/dim]")
                console.print(f"[dim]   Arguments bruts : {arguments}[/dim]")
                console.print(f"[dim]   Type arguments : {type(arguments)}[/dim]")
                
                log_verbose(f"Tool call brut complet : {call}")
                
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                        console.print(f"[dim]   Arguments après parsing : {arguments}[/dim]")
                    except json.JSONDecodeError as e:
                        console.print(f"[red]   ⌛ Erreur parsing JSON : {e}[/red]")
                        result = f"[ERROR] Invalid JSON arguments: {e}"
                        messages.append({
                            "role": "tool",
                            "content": result,
                            "name": function_name
                        })
                        continue
                
                if function_name == "read_file":
                    file_path = arguments.get("file_path") or arguments.get("path", "")

                    # Auto-correction STRICTE : seulement si le fichier EXISTE
                    if not file_path:
                        candidates = extract_file_paths_from_text(assistant_content, files_data, function_name)
                        # DURCISSEMENT : pour read_file, n'injecter QUE si score = 100 (existe)
                        existing_candidates = [(p, s, r) for p, s, r in candidates if s >= 100]
                        if existing_candidates:
                            file_path, score, reason = existing_candidates[0]
                            console.print(f"[yellow]🔧 AUTO-CORRECTION: file_path manquant[/yellow]")
                            console.print(f"[yellow]   → Fichier existant détecté: '{file_path}'[/yellow]")
                            console.print(f"[dim yellow]   → Raison: {reason}[/dim yellow]")
                            log_verbose(f"Auto-correction read_file: {file_path} (score={score}, raison={reason})")
                        else:
                            if candidates:
                                log_verbose(f"Auto-correction refusée pour read_file: aucun fichier EXISTANT trouvé (meilleur score: {candidates[0][1]})")
                            else:
                                log_verbose("Auto-correction échouée: aucun candidat trouvé")
                    
                    if not file_path:
                        console.print(f"[red]   ⌛ ARGUMENT MANQUANT: file_path est vide ou absent ![/red]")
                        result = "[ERROR] Missing required argument 'file_path'. Please specify which file to read."
                        messages.append({"role": "tool", "content": result, "name": function_name})
                        continue
                    
                    console.print(f"[green]   ✓ Fichier détecté : {file_path}[/green]")
                    display_path = normalize_repo_path(file_path)
                    normalized_requested = display_path.lower()
                    file_already_indexed = normalized_requested in indexed_files_normalized
                    user_confirmed = user_requested_full_content(messages, file_path)

                    if file_already_indexed and not user_confirmed:
                        notice = (
                            f"[PREVIEW MODE] File is already indexed. If you need full code, ask explicitly: \"Oui, charge le fichier {display_path}.\""
                        )
                        console.print(f"[yellow]ℹ️  {notice}[/yellow]")
                        messages.append({"role": "tool", "content": notice, "name": function_name})
                        continue

                    file_content = read_file_tool(file_path)
                    log_verbose(f"Fichier lu : {len(file_content)} caractères")
                    messages.append({"role": "tool", "content": file_content, "name": function_name})

                elif function_name == "search_in_files":
                    pattern = arguments.get("pattern") or arguments.get("query", "")
                    if not isinstance(pattern, str):
                        result = "[ERROR] Invalid pattern"
                    else:
                        result = search_in_files_tool(pattern)
                    messages.append({"role": "tool", "content": result, "name": function_name})

                elif function_name == "create_directory":
                    dir_path = arguments.get("dir_path") or arguments.get("path", "")

                    # Auto-correction avec SMART SKIP
                    if not dir_path:
                        candidates = extract_file_paths_from_text(assistant_content, files_data, function_name)
                        if candidates:
                            path, score, reason = candidates[0]
                            # Si c'est un fichier, extraire le répertoire parent
                            if '.' in Path(path).name:
                                dir_path = str(Path(path).parent) if Path(path).parent != Path('.') else None
                                if dir_path and dir_path != '.':
                                    console.print(f"[yellow]🔧 AUTO-CORRECTION: dir_path manquant[/yellow]")
                                    console.print(f"[yellow]   → Répertoire parent extrait: '{dir_path}' (depuis '{path}')[/yellow]")
                                    console.print(f"[dim cyan]   ℹ️  Note: write_file créera ce répertoire automatiquement[/dim cyan]")
                                    log_verbose(f"Auto-correction create_directory: {dir_path} (parent de {path})")
                                    # SMART SKIP : pas besoin de create_directory si write_file va le faire
                                    result = f"[SKIPPED] Directory '{dir_path}' will be created automatically by write_file. No need for explicit create_directory."
                                    messages.append({"role": "tool", "content": result, "name": function_name})
                                    console.print(f"[dim cyan]   ⏭️  SKIP: Le dossier sera créé par write_file[/dim cyan]")
                                    continue
                            else:
                                dir_path = path
                                console.print(f"[yellow]🔧 AUTO-CORRECTION: dir_path manquant[/yellow]")
                                console.print(f"[yellow]   → Répertoire détecté: '{dir_path}' (score: {score})[/yellow]")
                                console.print(f"[dim yellow]   → Raison: {reason}[/dim yellow]")
                                log_verbose(f"Auto-correction create_directory: {dir_path} (score={score}, raison={reason})")
                        else:
                            log_verbose("Auto-correction échouée: aucun candidat trouvé")
                    
                    if not dir_path or dir_path == '.':
                        console.print(f"[red]   ⌛ ARGUMENT MANQUANT: dir_path/path ![/red]")
                        result = "[ERROR] Missing required argument 'dir_path'. Please specify which directory to create."
                        messages.append({"role": "tool", "content": result, "name": function_name})
                        continue
                    
                    console.print(f"[green]   ✓ Répertoire détecté : {dir_path}[/green]")
                    result = create_directory_tool(dir_path)
                    log_verbose(f"Résultat de la création : {result}")
                    messages.append({"role": "tool", "content": result, "name": function_name})

                    # 🛑 STOP : Retour utilisateur obligatoire après confirmation
                    requires_user_return = True

                elif function_name == "list_directory":
                    dir_path = arguments.get("path", "")
                    if not isinstance(dir_path, str):
                        result = "[ERROR] Invalid directory path."
                    else:
                        console.print(f"[green]   ✓ Répertoire cible : {dir_path}[/green]")
                        result = list_directory_tool(dir_path)
                    messages.append({"role": "tool", "content": result, "name": function_name})

                elif function_name == "write_file":
                    file_path = arguments.get("file_path") or arguments.get("path", "")
                    content = arguments.get("content", "")
                    
                    # Auto-correction PERMISSIVE mais INTELLIGENTE
                    if not file_path:
                        candidates = extract_file_paths_from_text(assistant_content, files_data, function_name)
                        # Pour write_file, accepter score >= 70 (plus restrictif que 50)
                        valid_candidates = [(p, s, r) for p, s, r in candidates if s >= 70]
                        
                        # Vérification sémantique supplémentaire pour score < 100
                        if valid_candidates:
                            file_path, score, reason = valid_candidates[0]
                            
                            # Si le fichier n'existe pas (score < 100), vérifier l'intention
                            if score < 100:
                                # Le chemin doit avoir une extension valide
                                ext = Path(file_path).suffix.lower()
                                if not ext:
                                    log_verbose(f"Auto-correction refusée: pas d'extension pour nouveau fichier {file_path}")
                                    valid_candidates = []
                                # Le chemin ne doit pas finir par '?' ou contenir des caractères suspects
                                elif any(char in file_path for char in ['?', '*', '<', '>', '|']):
                                    log_verbose(f"Auto-correction refusée: caractères suspects dans {file_path}")
                                    valid_candidates = []
                        
                        if valid_candidates:
                            file_path, score, reason = valid_candidates[0]
                            is_new = score < 100
                            console.print(f"[yellow]🔧 AUTO-CORRECTION: file_path manquant[/yellow]")
                            console.print(f"[yellow]   → {'Nouveau fichier' if is_new else 'Fichier existant'}: '{file_path}' (score: {score})[/yellow]")
                            console.print(f"[dim yellow]   → Raison: {reason}[/dim yellow]")
                            log_verbose(f"Auto-correction write_file: {file_path} (score={score}, raison={reason}, nouveau={is_new})")
                        else:
                            log_verbose("Auto-correction échouée: aucun candidat valide trouvé")
                    
                    if not file_path:
                        console.print(f"[red]   ⌛ ARGUMENT MANQUANT: file_path/path ![/red]")
                        result = "[ERROR] Missing required argument 'file_path'. Please specify which file to write."
                        messages.append({"role": "tool", "content": result, "name": function_name})
                        continue
                    
                    console.print(f"[green]   ✓ Fichier détecté : {file_path}[/green]")
                    console.print(f"[magenta]🔍 DEBUG: AVANT appel write_file_tool()[/magenta]")
                    
                    result = write_file_tool(file_path, content)
                    
                    console.print(f"[magenta]🔍 DEBUG: APRÈS appel write_file_tool(), résultat: {result[:50]}...[/magenta]")
                    log_verbose(f"Résultat de l'écriture : {result}")
                    messages.append({"role": "tool", "content": result, "name": function_name})
                    
                    # 🛑 STOP : Retour utilisateur obligatoire après confirmation
                    requires_user_return = True
                    
                elif function_name == "execute_code":
                    file_path = arguments.get("file_path") or arguments.get("path", "")
                    
                    # Auto-correction STRICTE : seulement si le fichier EXISTE
                    if not file_path:
                        candidates = extract_file_paths_from_text(assistant_content, files_data, function_name)
                        # DURCISSEMENT : pour execute_code, n'injecter QUE si score = 100 (existe)
                        existing_candidates = [(p, s, r) for p, s, r in candidates if s >= 100]
                        if existing_candidates:
                            file_path, score, reason = existing_candidates[0]
                            console.print(f"[yellow]🔧 AUTO-CORRECTION: file_path manquant[/yellow]")
                            console.print(f"[yellow]   → Fichier existant détecté: '{file_path}'[/yellow]")
                            console.print(f"[dim yellow]   → Raison: {reason}[/dim yellow]")
                            log_verbose(f"Auto-correction execute_code: {file_path} (score={score}, raison={reason})")
                        else:
                            if candidates:
                                log_verbose(f"Auto-correction refusée pour execute_code: aucun fichier EXISTANT trouvé (meilleur score: {candidates[0][1]})")
                            else:
                                log_verbose("Auto-correction échouée: aucun candidat trouvé")
                    
                    if not file_path:
                        console.print(f"[red]   ⌛ ARGUMENT MANQUANT: file_path/path ![/red]")
                        result = "[ERROR] Missing required argument 'file_path'. Please specify which Python file to execute."
                        messages.append({"role": "tool", "content": result, "name": function_name})
                        continue
                    
                    console.print(f"[green]   ✓ Fichier détecté : {file_path}[/green]")
                    
                    # Vérifier la limite de tentatives
                    execution_count[file_path] = execution_count.get(file_path, 0) + 1
                    
                    if execution_count[file_path] > MAX_RETRIES:
                        result = f"[ERROR] Maximum execution attempts ({MAX_RETRIES}) reached."
                        console.print(f"[red]   ⌛ Limite atteinte[/red]")
                    else:
                        console.print(f"[dim]   🚀 Exécution : {file_path} ({execution_count[file_path]}/{MAX_RETRIES})[/dim]")
                        result = execute_code_tool(file_path)
                        
                        # 🛑 STOP : Retour utilisateur obligatoire après confirmation
                        requires_user_return = True
                    
                    messages.append({"role": "tool", "content": result, "name": function_name})
                    
                else:
                    console.print(f"[red]   ⌛ Outil inconnu : {function_name}[/red]")
                
                console.print(f"[magenta]🔍 DEBUG: === Fin tool call #{i+1} ===[/magenta]")
                
                # 🛑 STOP IMMÉDIAT après action nécessitant confirmation
                if requires_user_return:
                    console.print("[cyan]🛑 STOP IMMÉDIAT : Action critique validée. Arrêt du traitement des tool calls.[/cyan]")
                    console.print("[magenta]🔍 DEBUG: Break de la boucle for après action avec confirmation[/magenta]")
                    break  # Sort IMMÉDIATEMENT de la boucle for (plus d'autres tool calls traités)
            
            # 🛑 CONTRÔLE CRITIQUE : Retour utilisateur obligatoire après outil avec confirmation
            if requires_user_return:
                console.print("[cyan]🛑 PAUSE : Retour au contrôle utilisateur obligatoire.[/cyan]")
                console.print("[magenta]🔍 DEBUG: STOP forcé, sortie de la boucle while interne[/magenta]")
                break  # Sort de la boucle while interne → retour à "Vous>"
            
            # On a traité les tool calls, on reboucle pour que le modèle traite les résultats
            console.print("[magenta]🔍 DEBUG: TOUS les tool calls traités, on va reboucler[/magenta]")
            console.print("[dim]🔄 Retour au modèle...[/dim]")
            # La boucle while interne va recommencer et rappeler le modèle
        
        # Fin de la boucle interne
        if iteration >= max_iterations:
            console.print(f"[red]⚠️  Limite d'itérations atteinte ({max_iterations}). Retour à l'input utilisateur.[/red]")
        
        console.print("[magenta]🔍 DEBUG: SORTIE de la boucle interne, retour à 'Vous>'[/magenta]")


# -----------------------------
# Main
# -----------------------------
def main():
    global VERBOSE, REASONING_LEVEL, EXEC_TIMEOUT, MAX_RETRIES
    
    parser = argparse.ArgumentParser(description="Ollama Code-Assistant")
    parser.add_argument(
        "directory",
        nargs="?",
        default=".",
        help="Répertoire contenant le code à analyser (par défaut le répertoire courant).",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Active le mode verbeux (affiche tous les détails de debug)",
    )
    parser.add_argument(
        "-r", "--reasoning",
        choices=["low", "medium", "high"],
        default="medium",
        help="Niveau de réflexion du modèle (low=rapide, medium=équilibré, high=approfondi)",
    )
    parser.add_argument(
        "-t", "--exec-timeout",
        type=int,
        default=30,
        help="Timeout pour l'exécution de code en secondes (par défaut: 30)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Nombre maximum de tentatives d'exécution par fichier (par défaut: 3)",
    )
    args = parser.parse_args()

    VERBOSE = args.verbose
    REASONING_LEVEL = args.reasoning
    EXEC_TIMEOUT = args.exec_timeout
    MAX_RETRIES = args.max_retries
    
    if VERBOSE:
        console.print("[magenta]🔍 Mode VERBOSE activé[/magenta]")
    
    console.print(f"\n[bold cyan]🚀 Ollama Code-Assistant[/bold cyan]")
    console.print(f"[dim]Modèle : {MODEL_NAME}[/dim]")
    console.print(f"[dim]Niveau de réflexion : {REASONING_LEVEL}[/dim]")
    console.print(f"[dim]Timeout d'exécution : {EXEC_TIMEOUT}s[/dim]")
    console.print(f"[dim]Max tentatives : {MAX_RETRIES}[/dim]\n")

    root = Path(args.directory).resolve()
    if not root.is_dir():
        console.print(f"[red]⌛ Erreur : {root} n'est pas un répertoire valide.[/red]")
        sys.exit(1)

    files_data = collect_files(root)

    if not files_data:
        console.print("[red]⌛ Aucun fichier pertinent trouvé. Arrêt.[/red]")
        sys.exit(1)

    # Mettre à disposition des outils le cache des fichiers indexés
    global FILES_DATA_CACHE
    FILES_DATA_CACHE = files_data

    # On passe en mode chat
    chat_loop(files_data)


if __name__ == "__main__":
    main()
