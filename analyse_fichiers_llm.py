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
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import ollama
from tqdm import tqdm
from rich.console import Console
from rich.markdown import Markdown

console = Console()


# -----------------------------
# Configuration
# -----------------------------
MODEL_NAME = "gpt-oss:20b"
MAX_BYTES_PER_FILE = 500 * 1024  # 500 KB par défaut
MAX_TOTAL_BYTES = 5 * 1024 * 1024  # 5 Mo max total envoyés au modèle
SCRIPT_NAME = "analyse_fichiers_llm.py"  # Nom du script à exclure
VERBOSE = False  # Mode verbeux (défini par argument CLI)
REASONING_LEVEL = "medium"  # Niveau de réflexion : low, medium, high
EXEC_TIMEOUT = 30  # Timeout pour l'exécution de code (en secondes)
MAX_RETRIES = 3  # Nombre maximum de tentatives d'exécution


# -----------------------------
# Helpers
# -----------------------------
def log_verbose(message: str):
    """Affiche un message uniquement si VERBOSE est activé."""
    if VERBOSE:
        console.print(f"[dim magenta]🔍 DEBUG: {message}[/dim magenta]")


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

    console.print(f"[cyan]🔍 Scan du répertoire {root}...[/cyan]")
    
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
                                       ".md", ".json", ".yaml", ".yml", ".txt", ".rst"}:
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
    parts = [
        "You are a code assistant with tools to read, write, and execute files.",
        "",
        "IMPORTANT RULES:",
        "1. When user asks to modify/create code: ALWAYS use write_file() tool, don't just show code",
        "2. After writing code: ALWAYS use execute_code() to test it",
        "3. If execution fails: use write_file() to fix, then execute_code() again",
        "4. Read files with read_file() if you need to see current content",
        "5. Keep responses SHORT - use tools instead of long explanations",
        "",
        "Current files in repository:",
    ]
    for filename, content in files_data.items():
        parts.append(f"--- {filename} ---")
        parts.append(content)
    return "\n\n".join(parts)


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
    full_path = root / file_path
    if not full_path.exists() or not full_path.is_file():
        return f"[ERROR] File '{file_path}' not found."
    return read_file(full_path)


def write_file_tool(file_path: str, content: str) -> str:
    """
    Fonction appelée par le modèle pour écrire/modifier un fichier.
    Demande confirmation à l'utilisateur avant d'écrire.
    """
    root = Path.cwd()
    full_path = root / file_path
    
    # Vérifier que le chemin est sûr (pas de traversée de répertoire)
    try:
        full_path = full_path.resolve()
        if not str(full_path).startswith(str(root)):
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
    
    # Demander confirmation
    confirmation = console.input("\n[bold yellow]Autoriser cette modification ? (o/n) : [/bold yellow]")
    
    if confirmation.lower() not in ['o', 'oui', 'y', 'yes']:
        return "[CANCELLED] User cancelled the file modification."
    
    # Écrire le fichier
    try:
        with full_path.open("w", encoding="utf-8") as f:
            f.write(content)
        console.print(f"[green]✅ Fichier '{file_path}' modifié avec succès ![/green]")
        return f"[SUCCESS] File '{file_path}' written successfully ({len(content)} bytes)."
    except Exception as e:
        return f"[ERROR] Failed to write file: {e}"


def execute_code_tool(file_path: str) -> str:
    """
    Exécute un fichier Python de manière sécurisée.
    Demande confirmation à l'utilisateur avant d'exécuter.
    """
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
        if not str(full_path).startswith(str(root)):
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
    
    # Demander confirmation
    confirmation = console.input("\n[bold cyan]Autoriser l'exécution ? (o/n) : [/bold cyan]")
    
    if confirmation.lower() not in ['o', 'oui', 'y', 'yes']:
        return "[CANCELLED] User cancelled the execution."
    
    # Exécuter le code
    console.print(f"[dim]⏳ Exécution en cours (timeout: {EXEC_TIMEOUT}s)...[/dim]")
    log_verbose(f"Exécution de {file_path} avec timeout={EXEC_TIMEOUT}s")
    
    try:
        result = subprocess.run(
            ["python3", str(full_path)],
            cwd=str(root),  # Répertoire de travail = projet
            timeout=EXEC_TIMEOUT,
            capture_output=True,
            text=True,
            env={
                "PYTHONPATH": str(root),
                "PATH": "/usr/bin:/bin",  # PATH minimal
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
            console.print(stdout[:500])  # Limiter l'affichage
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
        
        log_verbose(f"Exécution terminée : returncode={result.returncode}, stdout={len(stdout)} chars, stderr={len(stderr)} chars")
        return response
        
    except subprocess.TimeoutExpired:
        error_msg = f"[ERROR] Execution timed out after {EXEC_TIMEOUT} seconds. The script may contain an infinite loop or is taking too long."
        console.print(f"[red]❌ {error_msg}[/red]")
        log_verbose("Timeout lors de l'exécution")
        return error_msg
        
    except Exception as e:
        error_msg = f"[ERROR] Execution failed: {e}"
        console.print(f"[red]❌ {error_msg}[/red]")
        log_verbose(f"Exception lors de l'exécution : {e}")
        return error_msg


# We expose these functions to Ollama as tools
TOOLS = [
    {
        "name": "read_file",
        "description": "Read a file's content. Use this before modifying files to see current content.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Relative path to the file"}
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write/modify a file. ALWAYS use this when user asks to create or modify code. Don't just show code in your response - write it with this tool.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Relative path to the file"},
                "content": {"type": "string", "description": "Complete file content to write"}
            },
            "required": ["file_path", "content"],
        },
    },
    {
        "name": "execute_code",
        "description": "Execute a Python file to test it. Use this after writing code to verify it works. If errors occur, fix the code and execute again.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Relative path to Python file"}
            },
            "required": ["file_path"],
        },
    }
]


def send_pending_tool_response(
    messages: List[Dict],
    function_name: str,
    tool_identifier: str,
    pending_tracker: Set[Tuple[str, str]],
) -> None:
    """Envoie immédiatement une réponse de tool indiquant l'attente utilisateur."""
    key = (function_name, tool_identifier)
    if key in pending_tracker:
        log_verbose(
            f"Pending tool response déjà envoyé pour {function_name} -> {tool_identifier}"
        )
        return

    pending_message = {
        "role": "tool",
        "name": function_name,
        "content": "[PENDING] Awaiting user confirmation..."
    }
    messages.append(pending_message)
    pending_tracker.add(key)

    console.print(
        "[dim yellow]⏳ Réponse temporaire envoyée au modèle (en attente de confirmation utilisateur).[/dim yellow]"
    )
    log_verbose(f"Pending tool response envoyé pour {function_name} -> {tool_identifier}")

    try:
        ollama.chat(
            model=MODEL_NAME,
            messages=messages,
            tools=TOOLS,
            stream=False,
            options={
                "num_ctx": 131072,
                "num_predict": 0,
            },
        )
    except Exception as e:
        log_verbose(f"Echec de l'envoi du pending tool response : {e}")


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
    
    console.print("[cyan]💬 Vous êtes maintenant connecté au modèle. Tapez votre question ou 'exit' pour quitter.[/cyan]")
    console.print(f"[dim]📦 Contexte chargé : {len(files_data)} fichiers en mémoire[/dim]")
    console.print(f"[dim]🛠️  Le modèle peut lire, modifier et exécuter des fichiers (avec votre confirmation)[/dim]")
    console.print(f"[dim]⏱️  Timeout d'exécution : {EXEC_TIMEOUT}s | Max tentatives : {MAX_RETRIES}[/dim]")
    console.print(f"[dim]💡 Tip: Le modèle utilisera les outils automatiquement, pas besoin de les demander explicitement[/dim]")

    messages = []
    context_sent = False
    execution_count = {}  # Track executions per question
    pending_tool_responses: Set[Tuple[str, str]] = set()
    tool_call_depth = 0  # Limite la profondeur des appels automatiques

    while True:
        user_input = console.input("\n[bold green]Vous> [/bold green]")
        if user_input.lower() in {"exit", "quit"}:
            console.print("[cyan]👋 Au revoir![/cyan]")
            break

        # Reset execution count for new question
        execution_count = {}
        tool_call_depth = 0  # Reset pour nouvelle question

        # Premier message : on inclut le contexte
        if not context_sent:
            full_message = f"{initial_context}\n\n---\n\nUser question: {user_input}"
            messages.append({"role": "user", "content": full_message})
            context_sent = True
            log_verbose(f"Premier message envoyé avec contexte ({len(initial_context)} caractères)")
        else:
            messages.append({"role": "user", "content": user_input})
            log_verbose(f"Message utilisateur ajouté : {user_input[:100]}...")

        console.print("[dim]🤖 Le modèle réfléchit...[/dim]")
        log_verbose(f"Nombre de messages dans l'historique : {len(messages)}")

        try:
            log_verbose(f"Appel à ollama.chat() avec modèle {MODEL_NAME}, reasoning={REASONING_LEVEL}")
            response = ollama.chat(
                model=MODEL_NAME,
                messages=messages,
                tools=TOOLS,
                stream=True,
                options={
                    "num_ctx": 131072,  # Contexte maximum pour gpt-oss
                },
            )
            log_verbose("Réponse du modèle reçue, début du streaming")
        except Exception as e:
            console.print(f"[red]❌ Erreur lors de l'appel au modèle : {e}[/red]")
            log_verbose(f"Exception complète : {e}")
            continue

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
            
            # Afficher le contenu si présent
            if "message" in chunk:
                msg = chunk["message"]
                
                # Détection du thinking (réflexion du modèle)
                if "thinking" in msg and msg["thinking"]:
                    thinking_part = msg["thinking"]
                    thinking_content += thinking_part
                    if not is_thinking:
                        console.print("[dim cyan]💭 Réflexion en cours...[/dim cyan]", end="")
                        is_thinking = True
                    console.print(thinking_part, end="")
                
                # Contenu textuel (réponse finale)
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

        console.print()  # Nouvelle ligne
        log_verbose(f"Streaming terminé. Thinking: {len(thinking_content)} chars, Contenu: {len(assistant_content)} chars")

        # Si le modèle a appelé des outils
        if has_tool_calls:
            console.print("[yellow]🔧 Le modèle appelle un outil...[/yellow]")
            log_verbose(f"Traitement de {len(tool_calls_data)} tool call(s)")
            
            tool_call_depth += 1
            
            # Ajouter le message de l'assistant avec les tool calls
            messages.append({
                "role": "assistant",
                "content": assistant_content,
                "tool_calls": tool_calls_data
            })
            
            for call in tool_calls_data:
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
                        console.print(f"[red]   ❌ Erreur parsing JSON : {e}[/red]")
                        result = f"[ERROR] Invalid JSON arguments: {e}"
                        messages.append({
                            "role": "tool",
                            "content": result,
                            "name": function_name
                        })
                        continue
                
                if function_name == "read_file":
                    file_path = arguments.get("file_path") or arguments.get("path", "")
                    
                    if not file_path:
                        console.print(f"[red]   ❌ ARGUMENT MANQUANT: file_path est vide ou absent ![/red]")
                        console.print(f"[red]   Arguments reçus : {arguments}[/red]")
                        result = "[ERROR] Missing required argument 'file_path'. The model did not provide the file path to read."
                        messages.append({
                            "role": "tool",
                            "content": result,
                            "name": function_name
                        })
                        continue
                    
                    console.print(f"[green]   ✓ Fichier détecté : {file_path}[/green]")
                    console.print(f"[dim]   📂 Lecture de : {file_path}[/dim]")
                    file_content = read_file_tool(file_path)
                    log_verbose(f"Fichier lu : {len(file_content)} caractères")
                    
                    # Ajouter le résultat de l'outil
                    messages.append({
                        "role": "tool",
                        "content": file_content,
                        "name": function_name
                    })
                    
                elif function_name == "write_file":
                    file_path = arguments.get("file_path") or arguments.get("path", "")
                    content = arguments.get("content", "")
                    
                    if not file_path:
                        console.print(f"[red]   ❌ ARGUMENT MANQUANT: file_path/path est vide ou absent ![/red]")
                        console.print(f"[red]   Arguments reçus : {arguments}[/red]")
                        console.print(f"[yellow]   💡 Le modèle a essayé d'écrire du code mais n'a pas spécifié le fichier.[/yellow]")
                        result = "[ERROR] Missing required argument 'file_path' or 'path'. The model must specify which file to write to."
                        messages.append({
                            "role": "tool",
                            "content": result,
                            "name": function_name
                        })
                        continue
                    
                    if not content:
                        console.print(f"[yellow]   ⚠️  AVERTISSEMENT: content est vide[/yellow]")

                    send_pending_tool_response(
                        messages,
                        function_name,
                        file_path,
                        pending_tool_responses,
                    )

                    console.print(f"[green]   ✓ Fichier détecté : {file_path}[/green]")
                    console.print(f"[dim]   ✏️  Écriture dans : {file_path}[/dim]")
                    result = write_file_tool(file_path, content)
                    log_verbose(f"Résultat de l'écriture : {result}")

                    # Ajouter le résultat de l'outil
                    messages.append({
                        "role": "tool",
                        "content": result,
                        "name": function_name
                    })
                    pending_tool_responses.discard((function_name, file_path))
                    
                elif function_name == "execute_code":
                    file_path = arguments.get("file_path") or arguments.get("path", "")
                    
                    if not file_path:
                        console.print(f"[red]   ❌ ARGUMENT MANQUANT: file_path/path est vide ou absent ![/red]")
                        console.print(f"[red]   Arguments reçus : {arguments}[/red]")
                        result = "[ERROR] Missing required argument 'file_path' or 'path'. The model must specify which file to execute."
                        messages.append({
                            "role": "tool",
                            "content": result,
                            "name": function_name
                        })
                        continue
                    
                    console.print(f"[green]   ✓ Fichier détecté : {file_path}[/green]")
                    
                    # Vérifier la limite de tentatives
                    execution_count[file_path] = execution_count.get(file_path, 0) + 1
                    
                    if execution_count[file_path] > MAX_RETRIES:
                        result = f"[ERROR] Maximum execution attempts ({MAX_RETRIES}) reached for {file_path}. Please review the code manually."
                        console.print(f"[red]   ❌ Limite de tentatives atteinte ({MAX_RETRIES})[/red]")
                        log_verbose(f"Limite d'exécution atteinte pour {file_path}")
                    else:
                        send_pending_tool_response(
                            messages,
                            function_name,
                            file_path,
                            pending_tool_responses,
                        )
                        console.print(f"[dim]   🚀 Exécution de : {file_path} (tentative {execution_count[file_path]}/{MAX_RETRIES})[/dim]")
                        result = execute_code_tool(file_path)
                        log_verbose(f"Résultat de l'exécution : {result[:200]}...")
                    
                    # Ajouter le résultat de l'outil
                    messages.append({
                        "role": "tool",
                        "content": result,
                        "name": function_name
                    })
                    pending_tool_responses.discard((function_name, file_path))
                    
                else:
                    console.print(f"[red]   ❌ Outil inconnu : {function_name}[/red]")
            
            # Limiter la profondeur des appels automatiques
            if tool_call_depth >= 5:
                console.print("[yellow]⚠️  Le modèle a fait plusieurs actions. Tapez 'continuer' pour qu'il continue, ou posez une nouvelle question.[/yellow]")
                continue_input = console.input("[bold green]Vous> [/bold green]")
                if continue_input.lower() not in {"continuer", "continue", "c"}:
                    # L'utilisateur a posé une nouvelle question
                    user_input = continue_input
                    messages.append({"role": "user", "content": user_input})
                    execution_count = {}
                    tool_call_depth = 0
                    # On ne fait pas de continue, on laisse le code continuer normalement
            
            # Re-call le modèle avec les résultats des outils
            console.print("[dim]🤖 Le modèle traite les résultats...[/dim]")
            console.print("[bold blue]Assistant> [/bold blue]", end="")
            log_verbose(f"Nouvel appel au modèle avec {len(messages)} messages")
            
            try:
                response = ollama.chat(
                    model=MODEL_NAME,
                    messages=messages,
                    tools=TOOLS,
                    stream=True,
                    options={
                        "num_ctx": 131072,
                    },
                )
                
                assistant_content = ""
                for chunk in response:
                    if "message" in chunk:
                        msg = chunk["message"]
                        if "thinking" in msg and msg["thinking"]:
                            console.print(msg["thinking"], end="")
                        if "content" in msg and msg["content"]:
                            content_part = msg["content"]
                            assistant_content += content_part
                            console.print(content_part, end="")
                
                console.print()
                log_verbose(f"Réponse finale après tool call : {len(assistant_content)} caractères")
                
            except Exception as e:
                console.print(f"\n[red]❌ Erreur : {e}[/red]")
                log_verbose(f"Exception lors du re-call : {e}")

        # Conserver la réponse dans le dialogue
        if assistant_content:
            messages.append({"role": "assistant", "content": assistant_content})
            log_verbose(f"Réponse de l'assistant ajoutée à l'historique")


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
        console.print(f"[red]❌ Erreur : {root} n'est pas un répertoire valide.[/red]")
        sys.exit(1)

    files_data = collect_files(root)

    if not files_data:
        console.print("[red]❌ Aucun fichier pertinent trouvé. Arrêt.[/red]")
        sys.exit(1)

    # On passe en mode chat
    chat_loop(files_data)


if __name__ == "__main__":
    main()
