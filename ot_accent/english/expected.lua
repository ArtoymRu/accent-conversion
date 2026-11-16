-- A span marked [text]{.expected} is an expected result: predicted before the experiments,
-- not yet measured. In the PDF it is set in coloured italics; elsewhere in italics.
function Span(el)
  if el.classes:includes("expected") then
    if FORMAT:match("latex") then
      local out = { pandoc.RawInline("latex", "\\expected{") }
      for _, inline in ipairs(el.content) do out[#out + 1] = inline end
      out[#out + 1] = pandoc.RawInline("latex", "}")
      return out
    end
    return pandoc.Emph(el.content)
  end
end
