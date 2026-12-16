{{- define "engine.selector" -}}
app.kubernetes.io/name: kv-tier-bench
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/component: engine
{{- end }}
