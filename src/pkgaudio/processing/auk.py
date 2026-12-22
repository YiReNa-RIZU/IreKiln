"""AuK の対話・音声プロンプト処理とバッチ化。"""

import copy
import json

from trainframework.data.manifest import resolve_path

NO_PROMPT = "|<no_prompt_audio>|"  # 参照音声がないとき指示の末尾に付ける（AuK と同じ）


def build_text_inputs(messages_batch, processor):
    """Qwen2.5-Omni の processor で対話をテキストエンコーダの入力に変換する（音声を含む場合は qwen_omni_utils で読む）。"""
    texts = processor.apply_chat_template(
        messages_batch, tokenize=False, add_generation_prompt=True
    )
    has_media = any(
        isinstance(c, dict) and c.get("type") in ("audio", "image", "video")
        for msgs in messages_batch
        for m in msgs
        for c in m["content"]
    )
    if not has_media:
        return processor(text=texts, padding=True, return_tensors="pt")
    from qwen_omni_utils import process_mm_info

    audios, images, videos = process_mm_info(messages_batch, use_audio_in_video=True)
    return processor(
        text=texts,
        audio=audios,
        images=images,
        videos=videos,
        padding=True,
        return_tensors="pt",
        use_audio_in_video=True,
    )


def audio_items(messages, role):
    """messages からある role の音声パスをすべて取り出す（キーは audio または audio_url）。"""
    if isinstance(messages, str):
        messages = json.loads(messages)
    return [
        item.get("audio") or item.get("audio_url")
        for message in messages
        if message.get("role") == role
        for item in message["content"]
        if isinstance(item, dict) and item.get("type") == "audio"
    ]


def resolve_row(row, root):
    """messages 内の相対音声パスを解決する（Qwen の processor もパスから音声を読む）。"""
    messages = row["messages"]
    messages = (
        json.loads(messages) if isinstance(messages, str) else copy.deepcopy(messages)
    )
    for message in messages:
        for item in message["content"]:
            if isinstance(item, dict) and item.get("type") == "audio":
                key = "audio" if item.get("audio") else "audio_url"
                item[key] = str(resolve_path(root, item.get(key)))
    return {**row, "messages": messages}


def split_messages(messages):
    """(条件の対話, 参照音声のパスまたは None, 目標音声のパスまたは None) を返す。

    条件の対話からは assistant を除く。音声を含まない user メッセージはテキストの末尾に NO_PROMPT を付ける。
    """
    messages = (
        json.loads(messages) if isinstance(messages, str) else copy.deepcopy(messages)
    )
    refs = audio_items(messages, "user")
    targets = audio_items(messages, "assistant")
    for message in messages:
        if message["role"] != "user":
            continue
        content = [item for item in message["content"] if isinstance(item, dict)]
        if any(item.get("type") == "audio" for item in content):
            continue
        for item in content:
            if item.get("type") == "text" and not item["text"].endswith(NO_PROMPT):
                item["text"] += NO_PROMPT
    cond = [m for m in messages if m["role"] != "assistant"]
    return cond, refs[-1] if refs else None, targets[-1] if targets else None
