"""Stable functional-axis names in the frozen model's output order."""
FUNCTIONAL_AXIS_NAMES = (
    'repair_proteostasis',
    'immune_inflammation',
    'hypoxia_myogenesis',
    'inflammatory_stress',
    'stromal_remodeling',
    'developmental_regulation',
    'proliferation',
    'metabolism_detoxification',
)

MANUSCRIPT_AXIS_NAMES = dict(zip(FUNCTIONAL_AXIS_NAMES, (
    'Homeostasis', 'Immune response', 'Hypoxia', 'Stress response',
    'Stromal remodeling', 'Development', 'Proliferation', 'Metabolism',
)))
FUNCTIONAL_AXIS_LABELS = {
    key: {'en': MANUSCRIPT_AXIS_NAMES[key], 'zh': chinese}
    for key, chinese in zip(FUNCTIONAL_AXIS_NAMES, (
        '稳态', '免疫应答', '缺氧', '应激反应', '基质重塑', '发育', '增殖', '代谢',
    ))
}
_AXIS_IDS = {label.lower().replace(' ', '_'): key
             for key, label in MANUSCRIPT_AXIS_NAMES.items()}
_AXIS_IDS.update({key: key for key in FUNCTIONAL_AXIS_NAMES})


def validate_axis_name(axis_name):
    """Resolve a manuscript label, snake-case equivalent or frozen identifier."""
    if isinstance(axis_name, str):
        key = axis_name.strip().lower().replace(' ', '_')
        if key in _AXIS_IDS:
            return _AXIS_IDS[key]
    raise ValueError('axis_name must be one of: ' + ', '.join(MANUSCRIPT_AXIS_NAMES.values()))
