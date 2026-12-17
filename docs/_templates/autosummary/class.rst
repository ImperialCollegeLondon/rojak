{# Modified from: https://github.com/sphinx-doc/sphinx/blob/a15c149a607a1dcbc07e0058108194726d382d9f/sphinx/ext/autosummary/templates/autosummary/class.rst #}

{{ name | escape | underline}}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}

   {% block methods %}
   .. automethod:: __init__
   {% if '__call__' in members %}
   .. automethod:: __call__
   {% endif %}

   {% if methods or '__call__' in members %}
   .. rubric:: {{ _('Methods') }}

   .. autosummary::
   {% if '__call__' in members %}
      ~{{ name }}.__call__
   {% endif %}
   {% for item in methods %}
      ~{{ name }}.{{ item }}
   {%- endfor %}
   {% endif %}
   {% endblock %}

   {% block attributes %}
   {% if attributes %}
   .. rubric:: {{ _('Attributes') }}

   .. autosummary::
   {% for item in attributes %}
      ~{{ name }}.{{ item }}
   {%- endfor %}
   {% endif %}
   {% endblock %}
