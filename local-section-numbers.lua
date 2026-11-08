-- The book prefixes every heading with its place in the book (2.1, 5.1).
-- Drop that first component so each lesson numbers its own sections from 1.

function Header(el)
  local number = el.attributes["number"]
  if number == nil or number == "" then
    return nil
  end

  local stripped = number:gsub("^%d+%.", "", 1)
  if stripped == number or stripped == "" then
    return nil
  end

  el.attributes["number"] = stripped

  local first = el.content[1]
  if first ~= nil and first.t == "Span" and first.classes:find("header-section-number") then
    first.content = pandoc.Inlines({ pandoc.Str(stripped) })
  end

  return el
end
