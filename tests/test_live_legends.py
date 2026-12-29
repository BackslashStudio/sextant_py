"""Legend layout through the native binding and pyplot."""

import pytest

import sextant
import sextant.pyplot as plt


@pytest.fixture(autouse=True)
def fresh_state():
    plt.close("all")
    plt.ioff()
    yield
    plt.close("all")


@pytest.mark.parametrize("kind", ["cartesian", "polar", "3d"])
def test_native_legend_layout(kind):
    fig = sextant.Figure()
    v = [0, 1]
    if kind == "polar":
        ax = fig.add_subplot_polar(1, 1, 1)
        ax.plot(v, v, name="one").plot(v, v, name="two")
    elif kind == "3d":
        ax = fig.add_subplot3d(1, 1, 1)
        ax.line3d(v, v, v, name="one").line3d(v, v, v, name="two")
    else:
        ax = fig.add_subplot(1, 1, 1)
        ax.line(v, v, name="one").line(v, v, name="two")
    without = fig.render_svg()[0]
    ax.legend(entries=[{"id": ax.last_object(), "label": "chosen"}])
    assert ">chosen</text>" in fig.render_svg()[0]
    assert ax.remove_legend() is ax
    assert fig.render_svg()[0] == without
    ax.legend(entries=[])
    assert fig.render_svg()[0] == without
    ax.legend(entries=None)
    default = fig.render_svg()[0]
    ax.legend(ncols=0, title="", title_fontsize=50)
    assert fig.render_svg()[0] == default
    opts = dict(anchor=sextant.LegendAnchor.OUTSIDE_TC, title="Heading", title_color="#ff00ff", title_fontsize=22)
    ax.legend(ncols=2, **opts)
    svg = fig.render_svg()[0]
    assert ">Heading</text>" in svg and 'fill="rgb(255,0,255)"' in svg
    ax.legend(ncols=999, **opts)
    assert fig.render_svg()[0] == svg
    with pytest.raises(ValueError, match="ncols"):
        ax.legend(ncols=-1)
    assert fig.render_svg()[0] == svg
    for size in [0, -1, float('inf'), float('nan')]:
        with pytest.raises(ValueError, match='title_fontsize'):
            ax.legend(title='Bad', title_fontsize=size)
        assert fig.render_svg()[0] == svg


def test_automatic_legend_retains_named_markerless_and_zero_width_series():
    fig = sextant.Figure()
    ax = fig.add_subplot(1, 1, 1)
    ax.scatter([0], [1], marker="none", name="reference")
    first = ax.last_object()
    ax.line([0, 1], [1, 2], linewidth=0, name="zero")
    second = ax.last_object()
    before = fig.render_svg()[0]
    ax.legend()
    auto = fig.render_svg()[0]
    assert ">reference</text>" in auto and ">zero</text>" in auto
    ax.legend(entries=[dict(id=first), dict(id=second)])
    assert fig.render_svg()[0] == before
    ax.legend(entries=None)
    assert fig.render_svg()[0] == auto


def test_explicit_keys_need_visible_ink():
    fig = sextant.Figure()
    ax = fig.add_subplot(1, 1, 1)
    ax.scatter([0], [1], filled=False, edge_linewidth=0)
    before = fig.render_rgba()[0]
    ax.legend(entries=[dict(id=ax.last_object(), label="hollow")])
    assert ">hollow</text>" not in fig.render_svg()[0]
    assert (before == fig.render_rgba()[0]).all()
    ax.line([0, 1], [1, 2], alpha=0)
    invisible = [ax.last_object()]
    ax.scatter_z([0], [1], [0], filled=False, edge_linewidth=0)
    invisible.append(ax.last_object())
    ax.scatter([0], [1], marker="none", err=sextant.ErrorBar(y_box_lo=[1]),
               errorbar=dict(linewidth=0, box_line=0))
    invisible.append(ax.last_object())
    ax.legend(entries=[dict(id=i, label="invisible") for i in invisible])
    assert ">invisible</text>" not in fig.render_svg()[0]
    ax.scatter([0], [1], filled=False, edge_linewidth=1, edgecolor="red")
    ax.legend(entries=[dict(id=ax.last_object(), label="outlined")])
    assert ">outlined</text>" in fig.render_svg()[0]


@pytest.mark.parametrize("width", [0, 2])
def test_explicit_outline_and_whisker_keys(width):
    fig = sextant.Figure()
    ax = fig.add_subplot(1, 1, 1)
    clear = (1., 0., 0., 0.)
    opts = dict(edgecolor="blue", linewidth=width)
    ax.bar([0], [1], color=clear, **opts)
    ids = [ax.last_object()]
    ax.bar_stack([0], [[1], [2]], colors=[clear, clear], **opts)
    ids.append(ax.last_object())
    ax.axspan(0, 1, color=clear, **opts)
    ids.append(ax.last_object())
    ax.scatter_z([0], [1], [2], marker="none", err=sextant.ErrorBar(y_cap_lo=[1]),
                 errorbar=dict(linewidth=width))
    ids.append(ax.last_object())
    ax.legend(entries=[dict(id=i, label="outline") for i in ids])
    assert fig.render_svg()[0].count(">outline</text>") == (5 if width else 0)


@pytest.mark.parametrize("edges,width", [(False, 1), (True, 0), (True, 1)])
def test_explicit_outline_only_3d_keys(edges, width):
    fig = sextant.Figure()
    ax = fig.add_subplot3d(1, 1, 1)
    opts = dict(color=(1., 0., 0., 0.), edges=edges, edgecolor="blue", edge_linewidth=width)
    grid = ([0, 1], [0, 1], [[1, 2], [2, 1]])
    ax.bar3d("xy", *grid, **opts)
    ids = [ax.last_object()]
    ax.surface("xy", *grid, colormap=False, **opts)
    ids.append(ax.last_object())
    ax.surface_tri([0, 1, 0], [0, 0, 1], [1, 2, 1], [0, 1, 2], **opts)
    ids.append(ax.last_object())
    ax.legend(entries=[dict(id=i, label="wire") for i in ids])
    assert fig.render_svg()[0].count(">wire</text>") == (3 if edges and width else 0)


def test_native_components_and_cell_boundaries():
    fig = sextant.Figure()
    ax = fig.add_subplot(1, 2, 1)
    other = fig.add_subplot(1, 2, 2)
    other.line([0, 1], [0, 1], name="foreign")
    ax.text("note", 0, 0)
    text = ax.last_object()
    ax.stack([0, 1], [[1, 2], [2, 1]], names=["lower", "upper"], show_legend=False)
    stack = ax.last_object()
    ax.pie([1, 2], labels=["wedge", ""])
    pie = ax.last_object()
    ax.legend(entries=[dict(id=pie, component=1, label="alias"), dict(id=stack),
                       dict(id=pie, component=0, label="alias"), dict(id=stack, component=0, label="")])
    svg = fig.render_svg()[0]
    assert svg.count(">wedge</text>") == 1  # original wedge label only
    assert svg.count(">alias</text>") == svg.count(">lower</text>") == 2
    assert svg.index(">alias</text>") < svg.index(">lower</text>") < svg.index(">upper</text>")
    for bad in [dict(id=other.last_object()), dict(id=text), dict(id=pie, component=2),
                dict(id=stack, component=2), {}, dict(id=0)]:
        with pytest.raises(ValueError, match="legend"):
            ax.legend(entries=[dict(id=stack), bad])
    with pytest.raises(TypeError, match="component"):
        ax.legend(entries=[dict(id=pie, component=-1)])
    assert fig.render_svg()[0] == svg


@pytest.mark.parametrize(("loc", "anchor"), [(5, "inside_cr"), (6, "inside_cl"), (7, "inside_cr"),
                                              (8, "inside_bc"), (9, "inside_tc"), (10, "inside_c"),
                                              ("outside right center", "outside_rc")])
def test_pyplot_legend_alignment(loc, anchor):
    fig, ax = plt.subplots()
    ax.plot([0, 1], label="one")
    plt.legend(loc=loc, bbox_to_anchor=(1.1, 0.25), borderaxespad=0, ncol=2, title="Heading",
               title_color="m", title_fontsize=18)
    svg = fig.core.render_svg()[0]
    ax.core.legend(anchor=anchor, anchor_x=1.1, anchor_y=0.25, margin=0, ncols=2, title="Heading",
                   title_color=(0.75, 0, 0.75), title_fontsize=25)
    assert fig.core.render_svg()[0] == svg


def test_pyplot_point_and_validation():
    fig, ax = plt.subplots()
    ax.plot([0, 1], label="one")
    ax.plot([1, 0], label="two")
    ax.legend(loc=(0.4, 0.6), ncols=2, ncol=1)
    svg = fig.core.render_svg()[0]
    ax.core.legend(anchor="inside_bl", anchor_x=0.4, anchor_y=0.6, margin=0, ncols=2)
    assert fig.core.render_svg()[0] == svg
    with pytest.raises(ValueError, match="rectangle"):
        ax.legend(["changed"], bbox_to_anchor=(0, 0, 1, 1))
    with pytest.raises(ValueError, match="finite"):
        ax.legend(bbox_to_anchor=(float("inf"), 0))
    with pytest.raises(ValueError, match="ncols"):
        ax.legend(["changed"], ncols=-1)
    for invalid in [dict(title_color='not-a-colour'), dict(loc='not-a-location'),
                    dict(borderaxespad=float('inf')), dict(offset_y=float('nan'))]:
        with pytest.raises((ValueError, TypeError)):
            ax.legend(['changed'], **invalid)
    assert fig.core.render_svg()[0] == svg
    ax.legend(fontsize='12')
    numeric_string = fig.core.render_svg()[0]
    ax.legend(fontsize=12)
    assert fig.core.render_svg()[0] == numeric_string


def test_figure_legend_skips_natively_detached_inset_on_replay():
    fig, ax = plt.subplots()
    inset = ax.inset_axes((.4, .4, .4, .4))
    x, = ax.plot([1, 2])
    y, = inset.plot([3, 4])
    leg = fig.legend([x, y], ['X', 'Y'])
    fig.core.remove_axes(inset.core)
    x.set_color('r')
    assert [t.get_text() for t in leg.get_texts()] == ['X']
    with pytest.raises(ValueError):
        fig.legend([y])


def test_numeric_positional_legend_labels():
    fig, ax = plt.subplots()
    ax.plot([1, 2])
    for owner in (ax, fig):
        assert [t.get_text() for t in owner.legend([123]).get_texts()] == ['123']


def test_figure_legend_handles_and_replay():
    fig, (ax, other) = plt.subplots(1, 2)
    discard, = ax.plot([1, 2])
    a, b = ax.eventplot([[1], [2]], label='events')
    line, = other.plot([2, 1], label='original')
    cell = ax.legend([a], ['local'])
    whole = plt.figlegend(handles=[a, line, a], labels=['global', 'other', 'again'], reverse=True,
                          ncol=2, title='All', title_fontsize=15, loc='outside upper center')

    def check():
        svg = fig.core.render_svg()[0]
        assert svg.index('>local<') < svg.index('>again<') < svg.index('>other<') < svg.index('>global<')
        assert '>All<' in svg and (a.get_label(), line.get_label()) == ('events', 'original')

    check()
    b.set_color('r')
    discard.remove()
    line.set_label('original')
    check()
    with pytest.raises(ValueError):
        ax.legend(handles=[line])
    with pytest.raises(ValueError):
        fig.legend([object()], ['proxy'])
    with pytest.raises(TypeError):
        fig.legend(handler_map={})
    check()
    fig.delaxes(other)
    b.set_color('g')
    assert '>other<' not in fig.core.render_svg()[0]
    with pytest.raises(ValueError):
        fig.legend(handles=[line])
    whole.remove()
    assert '>global<' not in fig.core.render_svg()[0] and '>local<' in fig.core.render_svg()[0]
    cell.remove()
    assert ax.get_legend() is None and '>local<' not in fig.core.render_svg()[0]


def test_reference_legend_handles_survive_replay():
    fig, ax = plt.subplots()
    discard, = ax.plot([1, 2])
    line = ax.axhline(1, label='threshold')
    span = ax.axvspan(0, 1, label='interval')
    ax.legend([line, span])
    fig.legend([span, line], ['band', 'limit'])
    discard.remove()
    svg = fig.core.render_svg()[0]
    assert svg.index('>threshold<') < svg.index('>interval<') < svg.index('>band<') < svg.index('>limit<')
    line.remove()
    svg = fig.core.render_svg()[0]
    assert '>threshold<' not in svg and '>limit<' not in svg and '>band<' in svg
    with pytest.raises(ValueError):
        fig.legend(handles=[line])


def test_polar_line_legend_handles_and_labels_survive_replay():
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='polar')
    discard, = ax.plot([0, 1], [1, 2])
    line, = ax.plot([1, 2], [2, 1], label='signal')
    fig.legend([line], ['selected'])
    discard.remove()
    ax.legend(labels=['local'])
    svg = fig.core.render_svg()[0]
    assert '>selected<' in svg and '>local<' in svg and line.get_label() == 'signal'


def test_explicit_marker_key_tracks_label_without_automatic_collection():
    fig, ax = plt.subplots()
    line = ax.ecdf([1, 2], marker='o', linestyle='none', label='signal', show_legend=False)
    fig.legend([line])
    ax.legend()
    line.set_label('edited')
    svg = fig.core.render_svg()[0]
    assert svg.count('>edited<') == 1 and '>signal<' not in svg
    line.set_label('')
    assert '>edited<' not in fig.core.render_svg()[0]


@pytest.mark.parametrize('patch', [False, True])
def test_explicit_box_keys_only_inherit_their_own_label(patch):
    fig, ax = plt.subplots()
    out = ax.boxplot([1, 2, 3], label='key', patch_artist=patch)
    primary, other = ('boxes', 'medians') if patch else ('medians', 'boxes')
    unnamed = [out[role][0] for role in ('whiskers', 'caps', other)]
    fig.legend([*unnamed, out[primary][0]])
    ax.legend(unnamed, ['whisker', 'cap', 'other'])
    svg = fig.core.render_svg()[0]
    assert svg.count('>key<') == 1
    assert all(f'>{name}<' in svg for name in ('whisker', 'cap', 'other'))


@pytest.mark.parametrize('opts', [dict(linewidth=0), dict(color='none', markerfacecolor='red')])
def test_marker_key_follows_replay_without_visible_stroke(opts):
    fig, ax = plt.subplots()
    line, = ax.plot([1, 2], '-o', label='A', **opts)
    leg = fig.legend([line])
    assert [t.get_text() for t in leg.get_texts()] == ['A']
    line.set_label('B')
    assert [t.get_text() for t in leg.get_texts()] == ['B']


def test_stem_labels_keep_distinct_key_owners():
    _, ax = plt.subplots()
    stem = ax.stem([1, 2], linefmt='r-', markerfmt='bo', label='group')
    stem.stemlines.set_label('child')
    leg = ax.legend(['child', 'group'])
    sources = leg._sources()
    assert sources[id(stem)][1]['id'] != sources[id(stem.stemlines)][1]['id']


def test_stem_labels_only_and_inactive_marker_rebind():
    fig, ax = plt.subplots()
    stem = ax.stem([1, 2], label='group')
    group = fig.legend(['override'])
    stem.markerline.set_marker(None)
    marker = ax.legend([stem.markerline], ['marker'])
    assert not marker.get_texts()
    stem.markerline.set_marker('o')
    stem.stemlines.set_visible(False)
    stem.baseline.set_visible(False)
    stem.markerline.set_label('child')
    assert [t.get_text() for t in marker.get_texts()] == ['marker']
    assert [t.get_text() for t in group.get_texts()] == ['override']


def test_stem_key_survives_named_child_taking_automatic_key():
    fig, ax = plt.subplots()
    stem = ax.stem([1, 2], label='group')
    legend = fig.legend([stem, stem], ['selected', ''])
    stem.markerline.set_visible(False)
    stem.baseline.set_visible(False)
    stem.stemlines.set_label('child')
    assert [t.get_text() for t in legend.get_texts()] == ['selected', 'group']
    assert '>selected<' in fig.core.render_svg()[0]


@pytest.mark.parametrize('figure', [False, True])
def test_legend_flags_follow_import_and_replaced_handle_detaches(figure):
    fig, ax = plt.subplots()
    line, = ax.plot([1, 2], label='source')
    owner = fig if figure else ax
    owner.legend(frameon=False)
    frameless = fig.core.style_yaml()
    legend = owner.legend()
    assert legend.get_frame_on()
    fig.core.apply_style_yaml(frameless)
    assert not legend.get_frame_on()
    fig.core.apply_style_yaml(frameless.replace('legend: true', 'legend: false'))
    assert not legend.get_visible()
    current = owner.legend([line], ['replacement'])
    assert not legend.get_texts()
    legend.remove()
    assert current.get_visible()


def test_explicit_hidden_stem_key_returns_when_revealed():
    fig, ax = plt.subplots()
    stem = ax.stem([1, 2], label='group')
    for part in stem:
        part.set_visible(False)
    fig.legend([stem], ['selected'])
    assert '>selected<' not in fig.core.render_svg()[0]
    stem.stemlines.set_visible(True)
    assert '>selected<' in fig.core.render_svg()[0]


def test_explicit_packed_keys_follow_only_the_selected_row():
    fig, ax = plt.subplots()
    a, b = ax.eventplot([[1], [2]], label='first')
    fig.legend([b])
    ax.legend([a, b], ['primary', 'secondary'])
    for color in ('C0', 'r', 'C0'):
        b.set_color(color)
        svg = fig.core.render_svg()[0]
        assert '>first<' not in svg and '>primary<' in svg and '>secondary<' in svg
    a.set_visible(False)
    svg = fig.core.render_svg()[0]
    assert '>primary<' not in svg and '>secondary<' in svg and '>first<' not in svg
    fig.legend([a], ['hidden'])
    assert '>hidden<' not in fig.core.render_svg()[0]
    a.set_visible(True)
    svg = fig.core.render_svg()[0]
    assert '>primary<' in svg and '>hidden<' in svg
    fig.legend([b])
    b.set_label('second')
    assert '>second<' in fig.core.render_svg()[0]
    b.set_label('')
    svg = fig.core.render_svg()[0]
    assert '>first<' not in svg and '>second<' not in svg and '>secondary<' in svg


def test_figure_labels_components_and_automatic_order():
    fig, (ax, other) = plt.subplots(1, 2)
    layers = ax.stackplot([0, 1], [1, 2], [2, 1], labels=['first', 'second'])
    wedges, _ = other.pie([1, 2], labels=['p', 'q'])
    fig.sca(ax)
    fig.legend(labels=['lower', 'upper', 'left', 'right'])
    svg = fig.core.render_svg()[0]
    assert svg.index('>lower<') < svg.index('>upper<') < svg.index('>left<') < svg.index('>right<')
    fig.legend([wedges[1], layers[0]], reverse=True)
    svg = fig.core.render_svg()[0]
    assert svg.index('>first<') < svg.rindex('>q<') and '>second<' not in svg
    assert [h.get_label() for h in [*layers, *wedges]] == ['first', 'second', 'p', 'q']
    fig.legend()
    assert '>second<' in fig.core.render_svg()[0]


@pytest.mark.parametrize('figure', [False, True])
def test_reversed_automatic_collects_new_and_zero_width_keys(figure):
    fig, ax = plt.subplots()
    ax.plot([1, 2], linewidth=0, label='zero')
    owner = fig if figure else ax
    legend = owner.legend(reverse=True)
    line, = ax.plot([2, 3], label='later')
    line.set_color('r')
    svg = fig.core.render_svg()[0]
    assert svg.index('>later<') < svg.index('>zero<')
    assert [t.get_text() for t in legend.get_texts()] == ['later', 'zero']
    owner.legend()
    svg = fig.core.render_svg()[0]
    assert svg.index('>zero<') < svg.index('>later<')


@pytest.mark.parametrize('twin', [False, True])
def test_rebinding_cell_legend_preserves_import_and_visible_labels(twin):
    fig, ax = plt.subplots()
    source = ax.twinx() if twin else ax
    line, = source.plot([1, 2], label='signal')
    legend = ax.legend([line], title='previous')
    fig.core.apply_style_yaml(fig.core.style_yaml('state').replace('previous', 'updated'))
    line.set_visible(False)
    assert not legend.get_texts()
    line.set_visible(True)
    assert [t.get_text() for t in legend.get_texts()] == ['signal']
    svg = fig.core.render_svg()[0]
    assert '>updated<' in svg and '>previous<' not in svg


def test_rebinding_figure_legend_preserves_imported_appearance():
    fig, ax = plt.subplots()
    line, = ax.plot([1, 2], label='signal')
    fig.legend([line], title='previous')
    state = fig.core.style_yaml('state').replace('previous', 'updated')
    fig.core.apply_style_yaml(state)
    line.set_color('r')
    svg = fig.core.render_svg()[0]
    assert '>updated<' in svg and '>previous<' not in svg and '>signal<' in svg


def test_figure_legend_interleaves_twin_before_next_cell():
    fig, (host, other) = plt.subplots(1, 2)
    twin = host.twinx()
    host.plot([1, 2], label='alpha')
    other.plot([1, 2], label='delta')
    twin.plot([2, 1], label='beta')
    host.plot([2, 3], label='gamma')
    fig.sca(host)
    for reverse in (False, True):
        legend = fig.legend(reverse=reverse)
        names = ['alpha', 'beta', 'gamma', 'delta']
        if reverse:
            names.reverse()
        assert [s.get_text() for s in legend.get_texts()] == names
        svg = fig.core.render_svg()[0]
        assert sorted(names, key=lambda s: svg.index(f'>{s}<')) == names


def test_figure_legend_style_keeps_destination_selection():
    fig = sextant.Figure()
    ax = fig.add_subplot(1, 1, 1)
    ax.line([1, 2], name='source')
    oid = ax.last_object()
    fig.legend(entries=[dict(id=oid, label='private')], ncols=3, title='Heading', title_fontsize=24)
    style, state = fig.style_yaml(), fig.style_yaml('state')
    assert 'Heading' not in style and 'Heading' in state and 'private' not in style + state
    fig.legend(entries=[dict(id=oid, label='destination')], title='Existing')
    assert fig.apply_style_yaml(style) == []
    svg = fig.render_svg()[0]
    assert '>Existing<' in svg and '>destination<' in svg and 'ncols: 3' in fig.style_yaml()
    assert fig.apply_style_yaml(state) == []
    svg = fig.render_svg()[0]
    assert '>Heading<' in svg and '>destination<' in svg and '>private<' not in svg
    fig.remove_legend()
    assert '>destination<' not in fig.render_svg()[0]
