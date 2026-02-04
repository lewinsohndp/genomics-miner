from genomics_miner.agents.accessibility_agent import AccessibilityAgent
import traceback

try:
    agent = AccessibilityAgent()
    print('Has _sources:', hasattr(agent, '_sources'))
    print('Has llm:', hasattr(agent, 'llm'))
    print('Dir:', [x for x in dir(agent) if not x.startswith('__')])
    if hasattr(agent, '_sources'):
        print('_sources:', agent._sources)
except Exception as e:
    traceback.print_exc()
