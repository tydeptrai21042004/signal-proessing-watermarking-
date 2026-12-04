"""Receiver access contracts for the retained image methods."""
from .benchmark.runner import access

def access_profile(method_id):
    a=access(method_id)
    return {'access_class':a,'is_blind':a.startswith('blind'),'uses_original_host':False,'method_family':'proposal' if method_id=='proposal' else 'baseline'}
