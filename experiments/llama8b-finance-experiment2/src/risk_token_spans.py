"""Match exact offset cues to the existing trace runner's content positions."""
from component_circuit import user_content_positions


def traceable_spans(tokenizer, ids, spans):
    user = set(user_content_positions(tokenizer, ids))
    verified = []
    for span in spans:
        positions = span["positions"]
        if any(p not in user and tokenizer.decode([ids[p]]).strip() for p in positions):
            raise ValueError("Non-whitespace cue token does not belong to the archived user content")
        keep = [p for p in positions if p in user]
        if not keep:
            raise ValueError("No traceable cue token remains")
        verified.append({**span, "positions":keep})
    return verified
