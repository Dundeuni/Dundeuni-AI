"""Local link advisory, separate from classifier decisions. Never opens a URL."""
from copy import deepcopy
import re

from .url_reputation import THREAT_TYPES, extract_urls

POLICY_VERSION = 'url-advisory-local-v1'
MAX_TEXT_CHARS = 4000
# Detection is for a caution message only, not URL validation or site reputation.
EXPLICIT_LINK = re.compile(r'(?:https?://|www\.)[^\s<>"\u201c\u201d]+', re.I)
DOMAIN_PATH = re.compile(
    r'(?<![\w@.-])(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+'
    r'[a-z]{2,63}/[^\s<>"\u201c\u201d]*', re.I)
HIDDEN_ADDRESS = re.compile(r'<\s*url\s*[><]|\[\s*url\s*\]|#url\b', re.I)

MESSAGES = {
    'unverified': ('링크가 포함되어 있습니다. 안전 여부는 확인하지 않았습니다. 접속하기 전 '
                   '공식 앱이나 직접 확인한 홈페이지에서 내용을 확인하고, 발신자에게 별도 연락해 보세요.'),
    'address_hidden': ('본문의 링크 주소가 가려져 있어 안전 여부를 확인할 수 없습니다. '
                       '원문 주소와 발신자를 확인하고 공식 앱이나 직접 확인한 홈페이지를 이용하세요.'),
    'no_known_match': ('조회한 위험 목록에서는 일치 항목을 찾지 못했습니다. 안전을 보장하지 않으므로 '
                       '공식 경로와 발신자를 확인하세요.'),
    'check_unavailable': ('링크의 안전 여부를 확인하지 못했습니다. '
                          '공식 앱이나 직접 확인한 홈페이지에서 내용을 확인하고 발신자에게 별도 연락해 보세요.'),
    'known_malicious': '위험 목록에 등록된 링크가 포함되어 있습니다. 해당 링크에 접속하지 마세요.',
}


def _link_candidates(text):
    spans = list(EXPLICIT_LINK.finditer(text))
    spans += [m for m in DOMAIN_PATH.finditer(text)
              if not any(a.start() <= m.start() < a.end() for a in spans)]
    values = []
    for match in sorted(spans, key=lambda m: m.start()):
        value = match.group().rstrip('.,;!?，。；！？\u2019\u201d]}')
        while value.endswith(')') and value.count(')') > value.count('('):
            value = value[:-1]
        if value and value not in values:
            values.append(value)
    return values


def assess_url_advisory(text, reputation=None):
    """Summarize already-supplied lookup results without any external I/O.

    Plain URL-like text may trigger caution; only a matching provider result
    for a URL actually present in the input can claim known malicious status.
    Returned data contains counts and plain messages, never clickable URLs.
    """
    if not isinstance(text, str) or len(text) > MAX_TEXT_CHARS:
        raise ValueError('Expected at most 4000 text characters')
    candidates = _link_candidates(text)
    hidden_count = len(HIDDEN_ADDRESS.findall(text))
    supported = set(extract_urls(text))
    supplied = reputation if isinstance(reputation, dict) else {}
    results = supplied.get('results', [])
    results = results if isinstance(results, list) else []
    relevant = [item for item in results if isinstance(item, dict)
                and isinstance(item.get('originalUrl'), str)
                and item['originalUrl'] in supported
                and item['originalUrl'] in candidates]
    matches = [item for item in relevant if item.get('status') == 'malicious'
               and isinstance(item.get('threatTypes'), list) and item['threatTypes']
               and all(isinstance(t, str) and t in THREAT_TYPES for t in item['threatTypes'])]
    found = {item['originalUrl'] for item in relevant if item.get('status') == 'not_found'}
    if not candidates:
        status = 'address_hidden' if hidden_count else 'no_links'
    elif matches:
        status = 'known_malicious'
    elif not hidden_count and found == set(candidates) and all(
            item.get('status') == 'not_found' for item in relevant):
        status = 'no_known_match'
    elif any(item.get('status') == 'unavailable' for item in relevant):
        status = 'check_unavailable'
    else:
        status = 'unverified'
    return dict(
        policyVersion=POLICY_VERSION, scope='ANALYZED_TEXT', status=status,
        severity=('none' if status == 'no_links' else 'danger' if matches else 'caution'),
        linkCandidateCount=len(candidates), hiddenAddressCount=hidden_count,
        targetVisited=False, classifierDecisionChanged=False, message=MESSAGES.get(status))


def apply_url_advisory(text_result, analyzed_text):
    """Add one independent field; do not change score, decision, quality or evidence."""
    output = deepcopy(text_result)
    output['urlAdvisory'] = assess_url_advisory(analyzed_text, output.get('urlReputation'))
    return output
