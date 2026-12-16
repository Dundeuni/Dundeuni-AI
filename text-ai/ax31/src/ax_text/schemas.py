from typing import Literal
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field, UUID4


class Quality(BaseModel):
    needsReview: bool
    reasonCodes: list[str]
    ocrUsed: bool
    poorOcrConfidence: bool
    layoutUncertain: bool
    contextDisagreement: bool


class UrlLookupItem(BaseModel):
    model_config = ConfigDict(extra='forbid')
    originalUrl: str
    lookupUrl: str | None
    schemeInferred: bool
    status: Literal['malicious', 'not_found', 'unavailable', 'disabled', 'skipped']
    reasonCode: str | None
    threatTypes: list[Literal['MALWARE', 'SOCIAL_ENGINEERING', 'UNWANTED_SOFTWARE']]
    cacheHit: bool
    lookupCheckedAt: str | None = None
    providerExpireTime: str | None = None


class UrlReputation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    provider: Literal['GOOGLE_WEB_RISK_LOOKUP']
    policyVersion: Literal['url-reputation-lookup-v1']
    enabled: bool
    status: Literal['no_urls', 'disabled', 'malicious', 'not_found', 'incomplete']
    checkedAt: str
    urlCount: int = Field(ge=0)
    submittedCount: int = Field(ge=0, le=5)
    targetVisited: Literal[False]
    notFoundMeaning: Literal['NO_KNOWN_THREAT_MATCH_NOT_A_SAFETY_GUARANTEE']
    results: list[UrlLookupItem]


class UrlAdvisory(BaseModel):
    """Local caution information; not a classifier prediction or safety certificate."""
    model_config = ConfigDict(extra='forbid')
    policyVersion: Literal['url-advisory-local-v1']
    scope: Literal['ANALYZED_TEXT']
    status: Literal['no_links', 'unverified', 'address_hidden', 'no_known_match',
                    'check_unavailable', 'known_malicious']
    severity: Literal['none', 'caution', 'danger']
    linkCandidateCount: int = Field(ge=0)
    hiddenAddressCount: int = Field(ge=0)
    targetVisited: Literal[False]
    classifierDecisionChanged: Literal[False]
    message: str | None


class TextRiskResponse(BaseModel):
    contractVersion: Literal['text-risk-1.0'] = 'text-risk-1.0'
    requestId: UUID4
    analysisId: UUID | None
    elementId: UUID | None
    sourceType: Literal['TEXT', 'IMAGE', 'SCREEN_CROP']
    status: Literal['COMPLETED'] = 'COMPLETED'
    decision: Literal['normal', 'phishing', 'defer']
    textDecision: Literal['normal', 'phishing', 'defer']
    decisionSource: Literal['TEXT_CLASSIFIER', 'KNOWN_MALICIOUS_URL']
    urlReputation: UrlReputation
    urlAdvisory: UrlAdvisory | None = None
    riskScore: float | None = Field(ge=0, le=1, allow_inf_nan=False)
    scoreScale: Literal['0..1']
    scoreMeaning: Literal['UNCALIBRATED_CLASSIFIER_SCORE']
    modelName: str
    modelVersion: str
    policyVersion: str
    text: str
    quality: Quality
    evidence: list[str]
    limitations: list[str]
    processingMs: float = Field(ge=0, allow_inf_nan=False)
